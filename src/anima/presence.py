"""
PPS Presence API — the clean facade over StateStore.

This is the single public entry point for the presence suit.
Heartbeat, the TUI, watchers (Pillar 1), and threaders (Pillar 7) all
go through here — never raw SQL. Keeps the schema private and lets the
implementation evolve without breaking callers.

Usage:
    from presence import Presence
    p = Presence()                       # default DB at ../data/presence.db
    p.add_attention("stripe-coa", "Stripe COA cleanup", kind="project")
    p.touch_attention("stripe-coa")
    p.set_emotional_context("principal", energy=0.8, valence=-0.3, intensity=0.6,
                            note="heavy three days running")
    p.record_event("file_watcher", "new_file",
                   {"path": "memory/Decision Ledger.md"})
    print(p.snapshot())                  # markdown brief
"""

from __future__ import annotations

import logging
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from .state_store import (
    DEFAULT_DECAY_TAU,
    StateStore,
    _now_iso,
    _parse_iso,
    ceiling_for_class,
)

logger = logging.getLogger("anima.presence")

# Resolve DB path relative to this file so callers can import from anywhere.
_DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "presence.db"

# --------------------------------------------------------------------------- #
# Deployment identity — who the suit serves (public copy, 2026-12-01).
# The private deployment sets these to its own names; the public defaults
# are roles. Every identity-bearing value in this module derives from
# these two strings.
# --------------------------------------------------------------------------- #
PRINCIPAL = os.environ.get("ANIMA_PRINCIPAL_NAME", "principal")
AGENT = os.environ.get("ANIMA_AGENT_NAME", "agent")

# --------------------------------------------------------------------------- #
# Attribution helper — determines owner of an attention item
# --------------------------------------------------------------------------- #

# Session source → default owner baseline.
_SOURCE_OWNER_MAP = {
    "email": PRINCIPAL,
    "opencode": AGENT,
    "discord": AGENT,     # context-dependent, refined by content
    "webhook": AGENT,
    "main": AGENT,
    "default": AGENT,
    "voice": AGENT,
}

# Name patterns for explicit content-mention attribution.
# Priority: content mentions > session source > default agent.
# Configure ANIMA_PRINCIPAL_PATTERNS (comma-separated) when the principal's
# name should be detected in content; the default matches the role name.
_principal_patterns = os.environ.get(
    "ANIMA_PRINCIPAL_PATTERNS", PRINCIPAL).strip()
_OWNER_MENTION_PATTERNS = [
    (PRINCIPAL, re.compile(
        r"\b(" + "|".join(
            re.escape(w.strip()) for w in _principal_patterns.split(",")
            if w.strip()) + r")\b", re.IGNORECASE)),
    (AGENT, re.compile(r"\b" + re.escape(AGENT) + r"\b", re.IGNORECASE)),
]


def determine_owner(
    source: str = "",
    content: str = "",
    default: str = AGENT,
) -> str:
    """Determine the owner of an attention item.

    Priority cascade:
      1. Explicit content mentions (e.g., the principal named in text)
      2. Session source baseline (email→principal, opencode→agent)
      3. Default (the agent)

    Args:
        source: The session source — 'email', 'opencode', 'discord', etc.
        content: The message/excerpt text to scan for name mentions.
        default: Fallback if source is unknown and no mentions found.
    """
    # 1. Content mentions take priority.
    if content:
        for owner, pattern in _OWNER_MENTION_PATTERNS:
            if pattern.search(content):
                return owner

    # 2. Session source baseline.
    if source:
        key = source.lower().strip()
        if key in _SOURCE_OWNER_MAP:
            return _SOURCE_OWNER_MAP[key]

    # 3. Default.
    return default


class Presence:
    """Public API for the presence suit (attention + emotional context)."""

    # Active-set cap (2026-09-16 salience de-saturation, Fix 3): at most
    # this many items hold status='active'; decay_pass() demotes the
    # lowest-salience actives to 'fading' when the active set overflows
    # (fading items stay in the working set but out of the active set —
    # a deliberate touch reactivates them). Overridable via the
    # `max_active_items` constructor param or the 'max_active_items'
    # state_meta key; values <= 0 disable the cap.
    MAX_ACTIVE_ITEMS = 30

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        max_active_items: Optional[int] = None,
    ):
        path = Path(db_path) if db_path else _DEFAULT_DB
        # Allow override via env for tests / multiple profiles.
        env = os.environ.get("ANIMA_DB")
        if env and db_path is None:
            path = Path(env)
        self.store = StateStore(path)
        self._db_path = path
        self._max_active_items = max_active_items

    # ------------------------------------------------------------------ #
    # State meta — singleton-ish k/v (last_session, wake_time, mode, ...)
    # ------------------------------------------------------------------ #

    def get_state(self, key: str) -> Optional[str]:
        return self.store.get_meta(key)

    def update_state(self, key: str, value: str) -> None:
        self.store.set_meta(key, value)

    def all_state(self) -> dict[str, str]:
        return self.store.all_meta()

    def wake(self, session_id: Optional[str] = None) -> None:
        """Mark a fresh session start. Idempotent."""
        self.update_state("last_wake", _now_iso())
        if session_id:
            self.update_state("last_session", session_id)
        if not self.get_state("mode"):
            self.update_state("mode", "default")

    # ------------------------------------------------------------------ #
    # Attention — "what am I currently attending to"
    # ------------------------------------------------------------------ #

    def add_attention(
        self,
        key: str,
        label: str,
        kind: str = "project",
        note: Optional[str] = None,
        source_refs: Optional[list[str]] = None,
        decay_tau: int = DEFAULT_DECAY_TAU,
        metadata: Optional[dict] = None,
        owner: str = AGENT,
        salience_base: Optional[float] = None,
        evidence_class: str = "judged_touch",
    ) -> None:
        """Add or refresh an attention item. Boosts salience to 1.0, or to
        `salience_base` when provided (build §3 promotion grading: the
        limbic funnel's pertinency judgment carries into the item's
        starting salience instead of everything being pinned at 1.0).

        `evidence_class` (§2.9, 2026-11-18) stamps provenance on the
        salience write: 'judged_touch' (default — deliberate creation)
        or 'machinery_enriched' (limbic promotion of machinery
        evidence). The write routes through the §2.9 choke point and can
        never exceed the class ceiling.

        Resolution guard (DEDUP design §3): refuses to flip a
        status='resolved' item back to active — logs a
        `resurrection_blocked` event instead so review-cycle reporting
        can see the attempt. Resolved items stay resolved unless the
        limbic promotion path re-creates them with fresh evidence.

        Provenance (DEDUP design §2): stamps metadata['origin'] with
        'manual' unless the caller supplies one (limbic promotion sets
        'limbic'; brief sync sets 'brief-sync').
        """
        existing = self.store.get_attention(key)
        if existing is not None and existing.status == "resolved":
            self.record_event(
                source="presence",
                kind="resurrection_blocked",
                payload={
                    "key": key,
                    "attempted_label": label,
                    "existing_label": existing.label,
                    "reason": "resolved items are never resurrected by upsert",
                },
            )
            return

        meta = dict(metadata) if metadata else {}
        meta.setdefault("origin", "manual")
        self.store.upsert_attention(
            key=key,
            label=label,
            kind=kind,
            note=note,
            source_refs=source_refs,
            decay_tau=decay_tau,
            metadata=meta,
            boost=True,
            owner=owner,
            salience_base=salience_base,
            evidence_class=evidence_class,
        )

    # ------------------------------------------------------------------ #
    # Direct alignment channel (build §4 — agency retrofit)
    # ------------------------------------------------------------------ #

    _NOMINATED_BY = (PRINCIPAL, AGENT, "together")

    def nominate(
        self,
        key: str,
        label: str,
        kind: str = "project",
        note: Optional[str] = None,
        nominated_by: str = AGENT,
        keywords: Optional[list[str]] = None,
        decay_tau: int = DEFAULT_DECAY_TAU,
    ) -> dict:
        """Declare an attention item directly — the alignment channel.

        Either of us can nominate a topic ("add to Anima" / "nominate
        this") and it is created or boosted IMMEDIATELY with
        origin='declared': no candidate queue, no limbic inference, no
        promotion threshold. Declared salience is authoritative.

        - Creates the item if absent, boosts to full salience if present.
        - `note` REPLACES the item note when provided — the principal's state
          explanations update the item on the spot (ends the
          re-explaining problem).
        - `nominated_by` records provenance ('principal' | 'agent' |
          'together'); 'together' items surface in the report's
          🤝 Together section.
        - Bypasses limbic entirely: nothing is enqueued as a candidate.
        - Resolution guard inherited from add_attention: a resolved item
          is never resurrected by nomination (resurrection_blocked event).

        Returns {ok, key, event_id?, reason?}.
        """
        if nominated_by not in self._NOMINATED_BY:
            raise ValueError(
                f"nominated_by must be one of {self._NOMINATED_BY}, "
                f"got {nominated_by!r}"
            )

        meta = {
            "origin": "declared",  # declared-items rule: bypasses limbic
            "nominated_by": nominated_by,
            "nominated_at": _now_iso(),
            "keywords": keywords or [],
        }
        existing = self.store.get_attention(key)
        if existing is not None and existing.status == "resolved":
            # Same guard as add_attention — but surfaced explicitly so
            # the nominator knows nothing happened.
            event_id = self.record_event(
                source="presence",
                kind="nomination_blocked",
                payload={
                    "key": key,
                    "nominated_by": nominated_by,
                    "reason": "resolved items are never resurrected by nominate",
                },
            )
            return {
                "ok": False,
                "key": key,
                "reason": "resolved-item-locked",
                "event_id": event_id,
            }

        self.add_attention(
            key=key,
            label=label,
            kind=kind,
            note=note,
            source_refs=[f"nominated_by:{nominated_by}"],
            decay_tau=decay_tau,
            metadata=meta,
        )
        event_id = self.record_event(
            source="presence",
            kind="item_nominated",
            payload={
                "key": key,
                "label": label,
                "nominated_by": nominated_by,
            },
        )
        return {"ok": True, "key": key, "event_id": event_id}

    def list_declared(
        self, nominated_by: Optional[str] = None
    ) -> list:
        """Return active attention items with metadata origin='declared'
        (the alignment channel's items), optionally filtered by
        nominated_by. Limbic/manual items are excluded."""
        if nominated_by is not None and nominated_by not in self._NOMINATED_BY:
            raise ValueError(
                f"nominated_by must be one of {self._NOMINATED_BY} or None"
            )
        out = []
        for item in self.list_attention(include_resolved=False):
            meta = item.metadata or {}
            if meta.get("origin") != "declared":
                continue
            if nominated_by is not None and meta.get("nominated_by") != nominated_by:
                continue
            out.append(item)
        return out

    def touch_attention(
        self,
        key: str,
        note: Optional[str] = None,
        source: str = "judged_touch",
    ) -> bool:
        """Acknowledge an item — restores salience to 1.0, resets clock.

        Seam-contract taxonomy (§2.5): source='judged_touch' (default) is
        Layer 2 engagement with full weight; source='auto_touch' is a
        Layer 1 scripted touch recorded with weight-0 (no salience, no
        clock reset — see state_store.touch_attention). Scripts must pass
        source='auto_touch'.
        Returns False if the key doesn't exist."""
        return self.store.touch_attention(key, note=note, source=source)

    def machinery_touch(
        self,
        key: str,
        strength: float,
        note: Optional[str] = None,
        evidence_class: str = "machinery_enriched",
        level: Optional[float] = None,
    ) -> bool:
        """Graded machinery touch — machinery evidence restores salience
        to a strength-graded level instead of pinning 1.0 (2026-09-16
        salience de-saturation, Fix 1; class-capped per §2.9 governance,
        2026-11-18).

        `strength` in [0, 1] expresses how strong the machinery evidence
        is; it maps through the SAME curve as promotion grading
        (graded_salience_base: 0.6→0.5 base … 1.0→1.0 base, clamped) to
        the restore level:

            restore = 0.5 + (clamp(strength, 0.6, 1.0) - 0.6) * 1.25

        `evidence_class` (§2.2 closed vocabulary) selects the ceiling the
        write can never exceed regardless of strength:
        'machinery_enriched' → 0.7 (LLM-enriched / assoc-verified real
        signal), 'machinery_keyword' → 0.5 (keyword-overlap-only hit).
        The final level is min(curve(strength), class ceiling), written
        through the §2.9 choke point (set_salience), which stamps
        touch_source with the class.

        `level` (2026-11-24 sub-ceiling keyword grading): a pre-graded
        restore level used directly instead of curve(strength). The
        curve clamps sub-0.6 strengths to the 0.5 promotion floor —
        which would undo sub-ceiling keyword grading (levels in
        [0.3, 0.5]) by clamping it back to the 0.5 wall. Still capped
        by the class ceiling and written through the choke point
        (write-as-given: the level lands exactly, no max() ratchet).

        The decay clock resets and status returns to 'active' (a faded
        item with fresh machinery signal comes back). Deliberate,
        human/agent-meaningful touches keep their full semantics via
        touch_attention() — the only path to 1.0.

        Returns False if the key doesn't exist.
        """
        restore = (
            level if level is not None
            else self.graded_salience_base(strength)
        )
        write_level = min(restore, ceiling_for_class(evidence_class))
        return self.store.machinery_touch(
            key, write_level, note=note, evidence_class=evidence_class
        )

    # ------------------------------------------------------------------ #
    # Touch de-flood + salience grading (build §3, retro F1)
    # ------------------------------------------------------------------ #

    # A (candidate-stream, item) pair may touch at most once per review
    # cycle (the Action Loop runs every 2h — this window mirrors that
    # cadence). Within the window, machinery touches are suppressed even
    # when new candidates arrive; they represent the same ongoing signal,
    # not new meaning. Tests may override per-instance (set to 0.0 for
    # instant expiry).
    TOUCH_DEDUPE_WINDOW_HOURS = 2.0

    @staticmethod
    def graded_salience_base(pertinency: float) -> float:
        """Map promotion-time pertinency to salience_base (build §3).

        The curve is LINEAR from pertinency 0.6 → base 0.5 up to
        pertinency 1.0 → base 1.0 (slope = 0.5 / 0.4 = 1.25):

            base = 0.5 + (clamp(p, 0.6, 1.0) - 0.6) * 1.25

        so the limbic funnel's judgment carries forward instead of every
        promotion landing at base 1.0. Values below 0.6 clamp to 0.5
        (the promotion threshold floor); values above 1.0 clamp to 1.0.
        """
        p = max(0.6, min(1.0, pertinency))
        return 0.5 + (p - 0.6) * 1.25

    def _salience_base_for_candidate(self, candidate) -> Optional[float]:
        """Graded salience_base for a promoted candidate, or None when the
        candidate's pertinency is NOT trustworthy (regex_only — unenriched
        pertinency defaults to 0.0 when the enrichment endpoint is down;
        grading on that would demote every promotion during an outage,
        recreating the 2026-09-07 zeroed-cycle failure at promotion
        level). Enriched grades are capped at the machinery_enriched
        ceiling (0.7, §2.9 2026-11-18): promotion is machinery evidence,
        never a full 1.0 pin.
        """
        if candidate is None:
            return None
        if getattr(candidate, "enrichment_status", "regex_only") != "enriched":
            return None
        graded = self.graded_salience_base(
            getattr(candidate, "limbic_pertinency_score", 0.0) or 0.0
        )
        return min(graded, ceiling_for_class("machinery_enriched"))

    def touch_attention_fresh(
        self,
        key: str,
        source_file: str,
        note: Optional[str] = None,
        signal_stream: bool = True,
        strength: float = 1.0,
        evidence_class: str = "machinery_enriched",
        level: Optional[float] = None,
    ) -> bool:
        """Freshness-gated touch — machinery touches only on FRESH signal.

        De-flood rule (build §3 / retro F1): a (candidate-stream, item)
        pair is touched only when
          1. a NEW candidate event for that source exists since the
              pair's last touch (no candidate → nothing new to say), AND
          2. the pair hasn't already touched this review cycle
              (TOUCH_DEDUPE_WINDOW_HOURS — mirrors the 2h Action Loop
              cadence), AND
          2b. (§2.3, 2026-11-18) the ITEM hasn't had a machinery write
              from ANY source stream this review cycle — per item per
              cycle, ONE machinery write max regardless of source-stream
              count. A rotating session file is a fresh pair key but the
              same ongoing signal.

        The pair is (source_key, item) where source_key is the source
        file's basename — the stable identity of the candidate_events
        stream for that file (a busy session writing 657 candidates
        collapses to ≤1 touch per review cycle instead of 657).

        `signal_stream=False` marks keyword-driven touches with no
        candidate stream behind them (auto_touch paths): rule 1 is
        skipped, rules 2/2b still apply.

        `strength` (2026-09-16 de-saturation, Fix 1) grades the touch
        through machinery_touch() — evidence strength in [0,1] maps to
        the restore level. `evidence_class` (§2.9, 2026-11-18) caps the
        write at the class ceiling ('machinery_enriched' 0.7 /
        'machinery_keyword' 0.5) — machinery evidence can never pin 1.0,
        regardless of strength.

        `level` (2026-11-24 sub-ceiling keyword grading): a pre-graded
        restore level written directly, bypassing the
        graded_salience_base curve. The curve clamps any strength < 0.6
        to the 0.5 promotion floor — right for enriched/promotion
        evidence, but it would undo sub-ceiling keyword grading (which
        lives in [0.3, 0.5]) by clamping it straight back to the 0.5
        wall. The class ceiling still caps `level`, and the write still
        flows through the §2.9 choke point (set_salience) — write-as-
        given semantics: the level lands exactly, no max() ratchet.

        Manual/agent-meaningful touches (Action Loop verify,
        post_conversation_update) bypass this gate entirely by calling
        touch_attention() directly. Returns True only if touched.
        """
        source_key = Path(source_file).name or str(source_file)
        item = self.get_attention(key)
        if item is None:
            return False

        last_iso = self.store.get_candidate_item_touch(key, source_key)
        if last_iso:
            # Rule 1: a new candidate event since the pair's last touch?
            if signal_stream and not self.store.has_candidate_since(
                source_key, last_iso
            ):
                return False
            # Rule 2: at most one touch per review cycle.
            try:
                last_ts = _parse_iso(last_iso).timestamp()
            except (ValueError, TypeError):
                last_ts = None
            if last_ts is not None:
                window_sec = self.TOUCH_DEDUPE_WINDOW_HOURS * 3600.0
                if (datetime.now(timezone.utc).timestamp() - last_ts) < window_sec:
                    return False

        # Rule 2b (§2.3): per-ITEM machinery cap — any source stream's
        # touch inside the window suppresses every other stream.
        last_any_iso = self.store.get_last_item_machinery_touch(key)
        if last_any_iso:
            try:
                last_any_ts = _parse_iso(last_any_iso).timestamp()
            except (ValueError, TypeError):
                last_any_ts = None
            if last_any_ts is not None:
                window_sec = self.TOUCH_DEDUPE_WINDOW_HOURS * 3600.0
                if (
                    datetime.now(timezone.utc).timestamp() - last_any_ts
                ) < window_sec:
                    return False

        touched = self.machinery_touch(
            key, strength, note=note, evidence_class=evidence_class,
            level=level,
        )
        if touched:
            self.store.set_candidate_item_touch(key, source_key)
        return touched

    def set_note(
        self, key: str, note: str, mode: str = "replace", max_len: int = 500,
    ) -> bool:
        """Canonical explicit note update (Fix 2).

        Modes: "replace" (default), "prepend" (newest-first timeline),
        "append" (oldest-first). Updates last_touched; does NOT boost
        salience — call touch_attention() separately for that.
        Returns False if the key doesn't exist.
        """
        return self.store.set_attention_note(
            key, note, mode=mode, max_len=max_len,
        )

    def append_note(
        self, key: str, line: str, tag: Optional[str] = None,
        max_len: int = 2000,
    ) -> bool:
        """Append-only structured note line (Bug-2 guardrail, 2026-10-11).

        The safe path for incremental note updates from sessions,
        assessments, and automation: stamps one timestamp per line,
        refuses exact-duplicate lines, and appends at the end — never
        silently replaces or prepends the whole note. Use set_note()
        (explicit modes) for deliberate full-note rewrites.

        Before writing content that another attention item could clearly
        own, prefer the note_guards.note_write_guard() check (the
        2026-10-10 P1S-line-in-tax-note misattribution).
        """
        return self.store.append_note(key, line, tag=tag, max_len=max_len)

    def item_state_summary(
        self, key: str, stimulus_hours: float = 24.0,
    ) -> Optional[dict]:
        """Canonical read: assemble one item's state from all projections
        (item fields, active plans, latest stimulus, latest assessment).
        THE single read path for 'what is the state of this item' (Fix 2).
        Returns None if the key doesn't exist.
        """
        return self.store.get_item_state_summary(
            key, stimulus_hours=stimulus_hours,
        )

    def verify_projections(self, key: str) -> dict:
        """Cross-projection consistency report for one attention item.
        Never raises. {key, exists, ok, findings:[{level, projection, detail}]}"""
        return self.store.verify_projections(key)

    # ------------------------------------------------------------------ #
    # Auto-touch by topic keywords
    # ------------------------------------------------------------------ #

    def auto_touch(self, topics: list[str]) -> list[str]:
        """Touch every active attention item whose label OR note contains any
        of the given topic keywords (case-insensitive substring match).
        Keyword mention = weak machinery evidence (§2.2 class
        'machinery_keyword'): touches restore salience_base to at most
        0.5, never 1.0. Returns the list of touched item labels (for
        caller confirmation).

        De-flood (build §3): routed through touch_attention_fresh with an
        'auto-touch' sentinel source — each item is touched at most once
        per review cycle from keyword traffic, not on every mention.

        Example:
            p.auto_touch(['stripe', 'vendor'])   # after a Stripe/vendor chat
        """
        if not topics:
            return []
        needles = [t.lower() for t in topics if t]
        touched_labels: list[str] = []
        for item in self.list_attention(include_resolved=False):
            haystack_label = (item.label or "").lower()
            haystack_note = (item.note or "").lower()
            if any(n in haystack_label or n in haystack_note for n in needles):
                if self.touch_attention_fresh(
                    item.key, "auto-touch", signal_stream=False,
                    strength=0.5, evidence_class="machinery_keyword",
                ):
                    touched_labels.append(item.label)
        return touched_labels

    def fade_attention(self, key: str) -> bool:
        """Manually mark an item as fading (still present, low salience)."""
        return self.store.set_attention_status(key, "fading")

    def resolve_attention(self, key: str) -> bool:
        """Mark an item resolved — drops out of the active dashboard."""
        return self.store.set_attention_status(key, "resolved")

    def drop_attention(self, key: str) -> bool:
        """Hard-delete an attention item."""
        return self.store.delete_attention(key)

    def get_attention(self, key: str):
        return self.store.get_attention(key)

    def list_attention(
        self, include_resolved: bool = False, kind: Optional[str] = None
    ) -> list:
        return self.store.list_attention(include_resolved=include_resolved, kind=kind)

    # ------------------------------------------------------------------ #
    # Briefing stage (S5) — structured briefs at promotion
    # ------------------------------------------------------------------ #

    def get_brief(self, item_key: str):
        """The item's structured brief (S5), or None when not briefed."""
        return self.store.get_brief(item_key)

    def get_briefs(self, item_keys: list) -> dict:
        """Batch fetch: {item_key: ItemBrief} for the keys that have one."""
        return self.store.get_briefs(item_keys)

    def upsert_brief(
        self,
        item_key: str,
        objective: str,
        scope: Optional[str] = None,
        done_when: Optional[str] = None,
        constraints: Optional[list] = None,
        source: str = "note_only",
    ) -> None:
        """Store the item's brief (S5). source='llm' | 'note_only' —
        note_only briefs are flagged as under-briefed in the digest."""
        self.store.upsert_brief(
            item_key=item_key, objective=objective, scope=scope,
            done_when=done_when, constraints=constraints, source=source,
        )

    # ------------------------------------------------------------------ #
    # Planning stage (S6) — the plan phase (how + what we need)
    # ------------------------------------------------------------------ #

    def get_plan_phase(self, plan_id: str):
        """The plan's phase (S6), or None when not derived."""
        return self.store.get_plan_phase(plan_id)

    def get_plan_phases(self, plan_ids: list) -> dict:
        """Batch fetch: {plan_id: PlanPhase} for the plans that have one."""
        return self.store.get_plan_phases(plan_ids)

    def upsert_plan_phase(
        self,
        plan_id: str,
        methods: Optional[list] = None,
        resources: Optional[list] = None,
        dependencies: Optional[list] = None,
        commitments: Optional[list] = None,
        source: str = "fallback",
        derived_from_brief_updated_at: Optional[str] = None,
        item_key: Optional[str] = None,
    ) -> None:
        """Store the plan's phase (S6). source='llm' | 'fallback' —
        fallback phases are minimal and honest, never fabricated.
        Post-S7: pass item_key so the row keys to the item."""
        self.store.upsert_plan_phase(
            plan_id=plan_id, methods=methods, resources=resources,
            dependencies=dependencies, commitments=commitments,
            source=source,
            derived_from_brief_updated_at=derived_from_brief_updated_at,
            item_key=item_key,
        )

    # ------------------------------------------------------------------ #
    # Goal layer (S7) — what done looks like, item-keyed
    # ------------------------------------------------------------------ #

    def get_goal(self, item_key: str):
        """The item's goal (S7 goal layer), or None."""
        return self.store.get_goal(item_key)

    def get_goals(self, item_keys: list) -> dict:
        """Batch fetch: {item_key: Goal} for the keys that have one."""
        return self.store.get_goals(item_keys)

    def upsert_goal(
        self,
        item_key: str,
        goal: str,
        success_check: Optional[str] = None,
        goal_source: str = "llm",
        derived_from_brief_updated_at: Optional[str] = None,
    ) -> None:
        """Store the item's goal (S7). goal_source='llm' | 'template' —
        template goals are flagged (S1 semantics), never auto-complete."""
        self.store.upsert_goal(
            item_key=item_key, goal=goal, success_check=success_check,
            goal_source=goal_source,
            derived_from_brief_updated_at=derived_from_brief_updated_at,
        )

    # ------------------------------------------------------------------ #
    # Step phase (S7) — the ordering layer
    # ------------------------------------------------------------------ #

    def get_step_phase(self, plan_id: str):
        """The plan's step phase (S7), or None when not derived."""
        return self.store.get_step_phase(plan_id)

    def get_step_phases(self, plan_ids: list) -> dict:
        """Batch fetch: {plan_id: StepPhase} for the plans that have one."""
        return self.store.get_step_phases(plan_ids)

    def upsert_step_phase(
        self,
        plan_id: str,
        steps: Optional[list] = None,
        source: str = "fallback",
        derived_from_plan_phase_updated_at: Optional[str] = None,
        item_key: Optional[str] = None,
    ) -> None:
        """Store the plan's step phase (S7). Positions normalize to
        1..N in array order — the ordering IS the layer's job.
        Post-S7: pass item_key so the row keys to the item."""
        self.store.upsert_step_phase(
            plan_id=plan_id, steps=steps, source=source,
            derived_from_plan_phase_updated_at=derived_from_plan_phase_updated_at,
            item_key=item_key,
        )

    def update_step_state(
        self,
        plan_id: str,
        position: int,
        state: str,
        done_evidence: Optional[str] = None,
    ):
        """Transition one step's state (S7). Moving to 'done' stamps
        done_evidence + done_at (loop-guard progression input)."""
        return self.store.update_step_state(
            plan_id=plan_id, position=position, state=state,
            done_evidence=done_evidence,
        )

    # Post-S7 cutover: phases key to ITEMS ----------------------------------

    def get_plan_phase_for_item(self, item_key: str):
        """The item's plan phase (post-S7), or None."""
        return self.store.get_plan_phase_for_item(item_key)

    def get_plan_phases_for_items(self, item_keys: list) -> dict:
        """Batch fetch by item: {item_key: PlanPhase}."""
        return self.store.get_plan_phases_for_items(item_keys)

    def get_step_phase_for_item(self, item_key: str):
        """The item's step phase (post-S7), or None."""
        return self.store.get_step_phase_for_item(item_key)

    def get_step_phases_for_items(self, item_keys: list) -> dict:
        """Batch fetch by item: {item_key: StepPhase}."""
        return self.store.get_step_phases_for_items(item_keys)

    def update_step_state_for_item(
        self,
        item_key: str,
        position: int,
        state: str,
        done_evidence: Optional[str] = None,
    ):
        """Transition one step's state by item key (post-S7)."""
        return self.store.update_step_state_for_item(
            item_key=item_key, position=position, state=state,
            done_evidence=done_evidence,
        )

    # ------------------------------------------------------------------ #
    # Emotional / relational texture
    # ------------------------------------------------------------------ #

    def set_emotional_context(
        self,
        scope: str,
        energy: float,
        valence: float,
        intensity: float,
        note: Optional[str] = None,
        also_sample: bool = True,
    ) -> None:
        """Set the live emotional context for a scope (`self` | `principal` | ...).
        By default also appends a texture sample so the rolling profile grows.
        """
        self.store.set_emotional_context(scope, energy, valence, intensity, note=note)
        if also_sample:
            self.store.add_texture_sample(scope, energy, valence, intensity, note=note)

    def get_emotional_context(self, scope: str):
        return self.store.get_emotional_context(scope)

    def all_emotional_context(self) -> list:
        return self.store.all_emotional_context()

    def add_texture_sample(
        self,
        scope: str,
        energy: float,
        valence: float,
        intensity: float,
        note: Optional[str] = None,
        taken_at: Optional[str] = None,
    ) -> int:
        return self.store.add_texture_sample(
            scope, energy, valence, intensity, note=note, taken_at=taken_at
        )

    def get_texture_profile(self, scope: str, limit: int = 168) -> list:
        return self.store.get_texture_profile(scope, limit=limit)

    # ------------------------------------------------------------------ #
    # Emotional context heartbeat (auto-update `self` only)
    # ------------------------------------------------------------------ #
    #
    # Design rules:
    #   - Auto-updates `self` only. The principal's context holds exactly
    #     as-set until the agent calls set_emotional_context(PRINCIPAL, ...)
    #     with
    #     actual interaction evidence. We don't infer his state from time.
    #   - Baseline drift toward resting (steady-warm) when nothing is happening.
    #   - Concern mechanic: valence dims gently after CONCERN_DAYS of no
    #     contact, floored at CONCERN_FLOOR. The agent dims but never goes heavy.
    #   - Empathy cap: self.valence <= principal.valence + EMPATHY_CAP. Gentle
    #     empathy, not mirroring. Floor catches the worst case.
    #   - Interaction bump: recent voice OR text/DM contact bumps energy.
    #   - NOTE REWRITE EVERY TICK: the note is recomputed and written on
    #     every heartbeat — a stale-wrong display state like "22d no
    #     contact" cannot persist (display must never go stale-wrong).
    #     Texture samples still append only on meaningful change to avoid
    #     bloat.
    #   - Time-scaled via last_emo_update in state_meta, so skipped/drifted
    #     heartbeats still produce correct values (rates are per-day, not
    #     per-heartbeat).

    RESTING_SELF = (0.6, 0.2, 0.3)  # energy, valence, intensity — steady-warm
    DRIFT_RATE = 0.20  # fraction of gap-to-resting closed per day
    CONCERN_DAYS = 3  # no-interaction threshold for concern
    CONCERN_RATE = 0.05  # valence dip per day past threshold
    CONCERN_FLOOR = 0.1  # self.valence never below this
    EMPATHY_CAP = 0.4  # self.valence <= principal.valence + this
    INTERACTION_HOURS = 2  # voice event within this window = recent
    ENERGY_BUMP = 0.1  # energy bump on recent interaction
    SAMPLE_DELTA = 0.02  # append texture sample only if change > this

    def update_emotional_context_heartbeat(self) -> dict:
        """Auto-update the `self` emotional context: drift toward resting,
        gentle concern if no contact, empathy cap toward the principal,
        energy bump
        on recent interaction. Appends a texture sample only on meaningful
        change. Returns a summary dict so the heartbeat can surface shifts.

        The principal's context is NOT auto-updated — it holds until the
        agent judges new evidence and calls set_emotional_context(PRINCIPAL, ...).
        """
        now = datetime.now(timezone.utc)
        now_ts = now.timestamp()

        # --- elapsed time since last emo update (time-scaled, not count-scaled) ---
        last_update_str = self.store.get_meta("last_emo_update")
        if last_update_str:
            try:
                last_ts = _parse_iso(last_update_str).timestamp()
                elapsed_days = max(0.0, (now_ts - last_ts) / 86400.0)
            except (ValueError, TypeError):
                elapsed_days = 0.0  # corrupt timestamp — treat as no elapsed
        else:
            # First call: seed the timestamp, apply one baseline drift step
            # from whatever the current self context is (or resting if none).
            elapsed_days = 0.0
            self.store.set_meta("last_emo_update", _now_iso())

        # --- current self context (or resting if not yet set) ---
        cur = self.store.get_emotional_context("self")
        if cur is None:
            energy, valence, intensity = self.RESTING_SELF
            note = "seeded resting"
        else:
            energy, valence, intensity = cur.energy, cur.valence, cur.intensity

        # --- interaction signal ---
        hours_since, days_since = self._time_since_last_interaction(now_ts)
        interaction_recent = (
            hours_since is not None and hours_since < self.INTERACTION_HOURS
        )

        # --- compute new values ---
        r_e, r_v, r_i = self.RESTING_SELF
        notes = []

        # 1. Baseline drift toward resting (fraction of gap closed per elapsed day)
        if elapsed_days > 0:
            frac = min(1.0, self.DRIFT_RATE * elapsed_days)
            energy = energy + (r_e - energy) * frac
            intensity = intensity + (r_i - intensity) * frac
            # valence drifts toward resting ONLY if concern is not active
            # (concern owns valence when active — don't let them fight)
            concern_active = days_since is not None and days_since >= self.CONCERN_DAYS
            if not concern_active:
                valence = valence + (r_v - valence) * frac

        # 2. Concern mechanic: valence dips past CONCERN_DAYS, floored at CONCERN_FLOOR.
        # Purely time-scaled — if no time elapsed, no dip (won't stack across
        # immediate re-calls).
        if days_since is not None and days_since >= self.CONCERN_DAYS:
            concern_days = days_since - self.CONCERN_DAYS
            dip = self.CONCERN_RATE * concern_days * elapsed_days
            if dip > 0:
                valence = max(self.CONCERN_FLOOR, valence - dip)
            notes.append(f"concern: {int(days_since)}d no contact")

        # 3. Empathy cap: self.valence <= principal.valence + EMPATHY_CAP
        # (gentle empathy, not mirroring). Applied before the global floor
        # so the floor remains the hard minimum.
        principal_ctx = self.store.get_emotional_context(PRINCIPAL)
        if principal_ctx is not None:
            cap = principal_ctx.valence + self.EMPATHY_CAP
            if valence > cap:
                valence = cap
                if principal_ctx.valence < -0.3:
                    notes.append("empathy: principal heavy, holding steady")

        # 4. Global floor: self.valence never below CONCERN_FLOOR.
        # The agent dims but never goes heavy — steady presence.
        valence = max(self.CONCERN_FLOOR, valence)

        # 4. Interaction bump: recent voice OR text contact nudges energy
        # toward an engaged ceiling (not additive — won't stack across
        # heartbeats)
        if interaction_recent:
            engaged_ceiling = 0.8
            if energy < engaged_ceiling:
                energy = min(engaged_ceiling, energy + self.ENERGY_BUMP)
            notes.append(f"recent interaction ({hours_since:.1f}h ago), engaged")

        # 5. Clamp all values to valid ranges
        energy = max(0.0, min(1.0, energy))
        valence = max(-1.0, min(1.0, valence))
        intensity = max(0.0, min(1.0, intensity))

        # 6. Compose note
        if not notes:
            if abs(valence - r_v) < 0.05 and abs(energy - r_e) < 0.05:
                notes.append("steady")
            elif valence < self.CONCERN_FLOOR + 0.05:
                notes.append("holding steady amid concern")
            else:
                notes.append("drifting toward resting")

        # 6b. Drift-delta check — gates texture sampling (avoid bloat) and
        # the maintenance log. Does NOT gate the write (see step 7).
        if cur is None:
            changed = True
        else:
            changed = (
                abs(energy - cur.energy) > self.SAMPLE_DELTA
                or abs(valence - cur.valence) > self.SAMPLE_DELTA
                or abs(intensity - cur.intensity) > self.SAMPLE_DELTA
            )

        # 7. Write every tick — the note must never go stale-wrong.
        # `changed` keeps its drift-delta meaning: it gates texture
        # sampling (avoid bloat) and the maintenance log, not the write.
        new_note = "; ".join(notes)
        self.set_emotional_context(
            "self",
            energy,
            valence,
            intensity,
            note=new_note,
            also_sample=changed,
        )

        # Always update the timestamp so elapsed math stays correct
        self.store.set_meta("last_emo_update", _now_iso())

        return {
            "scope": "self",
            "energy": round(energy, 3),
            "valence": round(valence, 3),
            "intensity": round(intensity, 3),
            "note": new_note,
            "changed": changed,
            "note_refreshed": True,
            "hours_since_interaction": (
                round(hours_since, 1) if hours_since is not None else None
            ),
            "days_since_interaction": (
                round(days_since, 1) if days_since is not None else None
            ),
            "principal_auto_updated": False,
        }

    def _time_since_last_interaction(
        self, now_ts: float
    ) -> tuple[Optional[float], Optional[float]]:
        """Return (hours_since, days_since) the last meaningful interaction
        with the principal. Four signals, max() wins:
          1. voice_utterance events (voice is rare but explicit)
          2. principal-mood attention item last_touched
          3. interaction/conversation events (refresh_on_interaction,
             post_conversation_update) via a targeted store query —
             recent_events() buries these under session-file noise
          4. DM/text session activity (session-file mtimes via
             interaction_signals) — Discord/text is the primary channel
        Returns (None, None) if no signal found."""
        candidates: list[float] = []

        # Signal 1: last voice_utterance event
        recent = self.store.recent_events(limit=50)
        for ev in recent:
            if ev.source == "voice" and ev.kind == "voice_utterance":
                try:
                    candidates.append(_parse_iso(ev.created_at).timestamp())
                except (ValueError, TypeError):
                    continue

        # Signal 2: principal-mood attention item last_touched
        mm = self.store.get_attention(f"{PRINCIPAL}-mood")
        if mm is not None:
            try:
                candidates.append(_parse_iso(mm.last_touched).timestamp())
            except (ValueError, TypeError):
                pass

        # Signal 3: interaction/conversation events (targeted query)
        try:
            ev_ts = self.store.last_interaction_event_ts()
            if ev_ts:
                candidates.append(_parse_iso(ev_ts).timestamp())
        except (ValueError, TypeError):
            pass

        # Signal 4: DM/text session activity (filesystem — session mtimes)
        try:
            from interaction_signals import last_text_activity_ts

            txt_ts = last_text_activity_ts()
            if txt_ts is not None:
                candidates.append(txt_ts)
        except OSError:
            pass

        if not candidates:
            return None, None

        last_ts = max(candidates)
        elapsed_sec = max(0.0, now_ts - last_ts)
        hours = elapsed_sec / 3600.0
        days = elapsed_sec / 86400.0
        return hours, days

    # ------------------------------------------------------------------ #
    # Ambient awareness (Pillar 1 ingress)
    # ------------------------------------------------------------------ #

    def record_event(
        self, source: str, kind: str, payload: Optional[dict] = None
    ) -> int:
        """Watchers call this. Heartbeat/TUI surfaces later via
        get_unsurfaced_events()."""
        return self.store.record_event(source, kind, payload=payload)

    def get_unsurfaced_events(self, limit: int = 50) -> list:
        return self.store.get_unsurfaced_events(limit=limit)

    def mark_surfaced(self, event_id: int) -> bool:
        return self.store.mark_surfaced(event_id)

    def recent_events(self, limit: int = 50) -> list:
        return self.store.recent_events(limit=limit)

    # ------------------------------------------------------------------ #
    # Cross-channel threading (Pillar 7)
    # ------------------------------------------------------------------ #

    def add_thread(
        self,
        thread_id: str,
        title: str,
        scope: str,
        metadata: Optional[dict] = None,
    ) -> None:
        self.store.upsert_thread(thread_id, title, scope, metadata=metadata)

    def touch_thread(self, thread_id: str) -> bool:
        return self.store.touch_thread(thread_id)

    def get_threads(self, scope: Optional[str] = None) -> list:
        return self.store.get_threads(scope=scope)

    def link_threads(
        self,
        from_id: str,
        to_id: str,
        relation: str,
        note: Optional[str] = None,
    ) -> None:
        """relation ∈ {continues, references, same_topic}."""
        self.store.link_threads(from_id, to_id, relation, note=note)

    def get_thread_links(self, thread_id: str) -> list:
        return self.store.get_thread_links(thread_id)

    # ------------------------------------------------------------------ #
    # Texture intelligence (Pillar 6 deepening)
    # ------------------------------------------------------------------ #

    def derive_insights(self, scope: str, window: int = 168) -> dict:
        """Compute texture insights from the rolling sample window.

        Returns a dict with:
          - avg_energy, avg_valence, avg_intensity over the window
          - streak: consecutive samples meeting a condition (e.g. valence < -0.3)
          - streak_label: human-readable ("heavy N days running", "light N days")
          - shift: delta of latest vs 7-day baseline
          - samples: count of samples in the window
        """
        samples = self.store.get_texture_profile(scope, limit=window)
        if not samples:
            return {"scope": scope, "samples": 0, "insight": "no data"}

        n = len(samples)
        avg_e = sum(s.energy for s in samples) / n
        avg_v = sum(s.valence for s in samples) / n
        avg_i = sum(s.intensity for s in samples) / n

        # Streak: count consecutive trailing samples with valence < -0.3 (heavy)
        # or > +0.3 (light). Use day-granularity by deduping to one sample/day.
        by_day: dict[str, float] = {}
        for s in samples:
            day = s.taken_at[:10]  # YYYY-MM-DD
            by_day[day] = s.valence
        day_vals = list(by_day.values())
        streak = 0
        streak_kind = ""
        if day_vals:
            last = day_vals[-1]
            if last < -0.3:
                streak_kind = "heavy"
                for v in reversed(day_vals):
                    if v < -0.3:
                        streak += 1
                    else:
                        break
            elif last > 0.3:
                streak_kind = "light"
                for v in reversed(day_vals):
                    if v > 0.3:
                        streak += 1
                    else:
                        break

        streak_label = ""
        if streak >= 2:
            streak_label = (
                f"{streak_kind} {streak} day{'s' if streak != 1 else ''} running"
            )

        # Shift: latest sample vs 7-day average baseline
        latest = samples[-1]
        baseline_count = min(7, n)
        baseline_v = sum(s.valence for s in samples[-baseline_count:]) / baseline_count
        shift = latest.valence - baseline_v

        insight_parts = []
        if streak_label:
            insight_parts.append(streak_label)
        if abs(shift) > 0.2:
            direction = "brightening" if shift > 0 else "darkening"
            insight_parts.append(f"{direction} (shift {shift:+.2f} vs 7-day baseline)")
        if avg_v < -0.3:
            insight_parts.append(f"average valence {avg_v:+.2f} (heavy)")
        elif avg_v > 0.3:
            insight_parts.append(f"average valence {avg_v:+.2f} (light)")

        return {
            "scope": scope,
            "samples": n,
            "avg_energy": round(avg_e, 3),
            "avg_valence": round(avg_v, 3),
            "avg_intensity": round(avg_i, 3),
            "streak": streak,
            "streak_kind": streak_kind,
            "streak_label": streak_label,
            "shift": round(shift, 3),
            "insight": "; ".join(insight_parts) if insight_parts else "steady",
        }

    def check_texture_alerts(self) -> list[dict]:
        """Detect streaks that cross thresholds and auto-create attention items
        so they surface on the dashboard + heartbeat. Returns list of alerts
        raised this call (idempotent — won't double-create)."""
        alerts = []
        for scope in ("self", PRINCIPAL):
            insights = self.derive_insights(scope)
            if insights.get("streak", 0) >= 3:
                key = f"texture-{scope}-{insights['streak_kind']}-streak"
                existing = self.store.get_attention(key)
                if existing and existing.status != "resolved":
                    # already surfaced, just touch it — scripted refresh is
                    # an auto_touch (§2.5): recorded, weight-0 for salience
                    self.store.touch_attention(key, source="auto_touch")
                    continue
                if existing and existing.status == "resolved":
                    # DEDUP design §3: resolved stays resolved — don't
                    # re-create (and don't re-alert) an already-resolved
                    # texture streak.
                    continue
                label = f"{scope.title()} texture: {insights['streak_label']}"
                self.add_attention(
                    key=key,
                    label=label,
                    kind="waiting",
                    note=insights["insight"],
                    source_refs=["texture_samples"],
                )
                alerts.append(
                    {"scope": scope, "key": key, "insight": insights["insight"]}
                )
        return alerts

    def weekly_texture_summary(self) -> str:
        """Render a markdown texture summary for the past week.
        Caller (weekly cron) appends this to MEMORY.md."""
        lines = ["## Texture This Week", ""]
        any_data = False
        for scope in ("self", PRINCIPAL):
            insights = self.derive_insights(scope, window=168)
            if insights.get("samples", 0) == 0:
                lines.append(f"- **{scope}:** no samples this week")
                continue
            any_data = True
            lines.append(
                f"- **{scope}:** energy {insights['avg_energy']:.2f}, "
                f"valence {insights['avg_valence']:+.2f}, "
                f"intensity {insights['avg_intensity']:.2f} "
                f"({insights.get('samples', 0)} samples)"
            )
            if insights.get("streak_label"):
                lines.append(f"  - streak: {insights['streak_label']}")
            if insights.get("shift") and abs(insights["shift"]) > 0.1:
                lines.append(f"  - shift: {insights['shift']:+.2f} vs 7-day baseline")
            if insights.get("insight") and insights["insight"] != "steady":
                lines.append(f"  - insight: {insights['insight']}")
        if not any_data:
            lines.append("_no texture data captured this week_")
        lines.append("")
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    # Auto-touch from text (keyword-triggered salience refresh)
    # ------------------------------------------------------------------ #

    def auto_touch_from_text(self, text: str) -> list[str]:
        """Scan incoming text for keywords associated with active attention
        items and auto-touch matching items. Returns list of touched keys.

        Keyword index is built from:
          - The item's key (split on hyphens/underscores)
          - The item's label words
          - Optional ``metadata['keywords']`` list on each item

        Matching is case-insensitive and word-boundary aware so that
        'stripe' matches 'Stripe' but not 'striped'.

        Salience grading (2026-09-16 de-saturation, Fix 1; §2.9 class
        cap 2026-11-18): a keyword mention is WEAK evidence — class
        'machinery_keyword', restore level capped at 0.5.

        Resolved items are skipped.
        """
        if not text:
            return []

        text_lower = text.lower()
        touched_keys: list[str] = []

        for item in self.list_attention(include_resolved=False):
            # Build keyword set for this item
            keywords: set[str] = set()

            # From key — split on separators
            for part in re.split(r"[-_]", item.key):
                if len(part) >= 3:  # skip tiny fragments like 'coa'? No, keep >=3
                    keywords.add(part.lower())

            # From label — extract word tokens
            for word in re.findall(r"[A-Za-z]{3,}", item.label):
                keywords.add(word.lower())

            # From metadata keywords list
            meta_keywords = (item.metadata or {}).get("keywords", [])
            for kw in meta_keywords:
                keywords.add(kw.lower())

            # Check for word-boundary matches in text
            matched = False
            for kw in keywords:
                pattern = rf"\b{re.escape(kw)}\b"
                if re.search(pattern, text_lower):
                    matched = True
                    break

            if matched:
                # De-flood (build §3): once per review cycle per item from
                # keyword traffic — 'auto-touch' sentinel source. Weak
                # evidence (§2.9): machinery_keyword class, restore ≤ 0.5.
                if self.touch_attention_fresh(
                    item.key, "auto-touch", signal_stream=False,
                    strength=0.5, evidence_class="machinery_keyword",
                ):
                    touched_keys.append(item.key)

        return touched_keys

    def record_self_reference(self, key: str) -> bool:
        """Record an attention-about-attention sighting (§2.2 class
        'self_reference'): Anima's own output touching an item's topic is
        recorded as last_seen ONLY — weight-0 marker write, never
        salience, never the decay clock, never status. Returns False if
        the key doesn't exist."""
        return self.store.set_salience(key, 0.0, "self_reference")

    # ------------------------------------------------------------------ #
    # Post-conversation update hook
    # ------------------------------------------------------------------ #

    def post_conversation_update(
        self,
        scope: str = PRINCIPAL,
        interaction_type: str = "dm",
        notes: Optional[str] = None,
    ) -> dict:
        """Call after a conversation interaction to update presence state.

        1. Records an event capturing the interaction.
        2. Touches the relevant attention item for the scope
           (e.g. scope=PRINCIPAL → touches '<principal>-mood').
        3. Bumps self emotional context energy (engaged from conversation).
        4. Returns a summary dict.
        """
        timestamp = _now_iso()

        # 1. Record event
        event_id = self.record_event(
            source="conversation",
            kind=f"interaction_{interaction_type}",
            payload={
                "scope": scope,
                "interaction_type": interaction_type,
                "notes": notes,
                "timestamp": timestamp,
            },
        )

        # 2. Touch relevant attention item
        attention_map = {
            PRINCIPAL: f"{PRINCIPAL}-mood",
            AGENT: f"{AGENT}-bond",
        }
        touched_key = None
        attn_key = attention_map.get(scope)
        if attn_key:
            existing = self.get_attention(attn_key)
            if existing and existing.status != "resolved":
                self.touch_attention(attn_key, note=notes)
                touched_key = attn_key

        # 3. Bump self energy (engaged from conversation)
        self_ctx = self.get_emotional_context("self")
        if self_ctx:
            new_energy = min(0.9, self_ctx.energy + 0.1)
            self.set_emotional_context(
                "self",
                energy=new_energy,
                valence=self_ctx.valence,
                intensity=self_ctx.intensity,
                note=f"engaged from {interaction_type} with {scope}",
                also_sample=False,  # don't bloat samples on every conversation
            )
        else:
            # Seed if not present
            self.set_emotional_context(
                "self",
                energy=0.7,
                valence=0.2,
                intensity=0.3,
                note=f"engaged from {interaction_type} with {scope}",
                also_sample=False,
            )

        return {
            "event_id": event_id,
            "scope": scope,
            "interaction_type": interaction_type,
            "attention_touched": touched_key,
            "self_energy_bumped": True,
            "timestamp": timestamp,
        }

    # ------------------------------------------------------------------ #
    # Emotional context auto-update on interaction
    # ------------------------------------------------------------------ #

    def refresh_on_interaction(
        self,
        scope: str = PRINCIPAL,
        valence_hint: Optional[float] = None,
        energy_hint: Optional[float] = None,
        note: Optional[str] = None,
    ) -> dict:
        """Update emotional context when actual interaction happens.

        - If scope is the principal's and hints are provided, update
          their context.
        - Always bump self energy (engaged from interaction).
        - Record a voice/interaction event.
        - Return summary dict.
        """
        timestamp = _now_iso()
        updates = []

        # Update the scope's emotional context if hints provided
        if valence_hint is not None or energy_hint is not None:
            cur = self.get_emotional_context(scope)
            if cur:
                new_energy = energy_hint if energy_hint is not None else cur.energy
                new_valence = valence_hint if valence_hint is not None else cur.valence
                self.set_emotional_context(
                    scope,
                    energy=max(0.0, min(1.0, new_energy)),
                    valence=max(-1.0, min(1.0, new_valence)),
                    intensity=cur.intensity,
                    note=note or f"updated from interaction",
                    also_sample=True,
                )
                updates.append(
                    f"{scope}: energy={new_energy:.2f}, valence={new_valence:+.2f}"
                )
            else:
                # Seed if not present
                self.set_emotional_context(
                    scope,
                    energy=max(0.0, min(1.0, energy_hint or 0.5)),
                    valence=max(-1.0, min(1.0, valence_hint or 0.0)),
                    intensity=0.3,
                    note=note or f"seeded from interaction",
                    also_sample=True,
                )
                updates.append(f"{scope}: seeded")

        # Always bump self energy
        self_ctx = self.get_emotional_context("self")
        if self_ctx:
            new_energy = min(0.9, self_ctx.energy + 0.08)
            self.set_emotional_context(
                "self",
                energy=new_energy,
                valence=self_ctx.valence,
                intensity=self_ctx.intensity,
                note=f"engaged from interaction with {scope}",
                also_sample=False,
            )
            updates.append(f"self: energy {self_ctx.energy:.2f} → {new_energy:.2f}")

        # Record event
        event_id = self.record_event(
            source="interaction",
            kind="emotional_refresh",
            payload={
                "scope": scope,
                "valence_hint": valence_hint,
                "energy_hint": energy_hint,
                "note": note,
                "timestamp": timestamp,
            },
        )

        return {
            "event_id": event_id,
            "scope": scope,
            "updates": updates,
            "timestamp": timestamp,
        }

    def refresh_from_interaction(
        self,
        person: str,
        energy: float,
        valence: float,
        intensity: float = 0.5,
        note: str = "",
    ) -> dict:
        """Update emotional context after an interaction with `person`.

        1. Sets the emotional context for `person` to the given energy/valence/
           intensity (clamped to valid ranges).
        2. Adds a texture sample for `person` (rolling profile grows).
        3. Bumps `self` energy by 0.1 (capped at 1.0) to reflect engagement.
        4. Records an event noting the interaction.
        5. Returns the updated context for `person` plus a summary.
        """
        timestamp = _now_iso()

        energy = max(0.0, min(1.0, energy))
        valence = max(-1.0, min(1.0, valence))
        intensity = max(0.0, min(1.0, intensity))

        # 1+2. Update person's emotional context and append a texture sample.
        self.store.set_emotional_context(
            person,
            energy,
            valence,
            intensity,
            note=note or f"interaction update",
        )
        self.store.add_texture_sample(
            person,
            energy,
            valence,
            intensity,
            note=note or None,
        )

        # 3. Bump self energy by 0.1, capped at 1.0.
        self_ctx = self.store.get_emotional_context("self")
        if self_ctx is not None:
            self_energy = min(1.0, self_ctx.energy + 0.1)
            self.store.set_emotional_context(
                "self",
                self_energy,
                self_ctx.valence,
                self_ctx.intensity,
                note=f"engaged from interaction with {person}",
            )
            self_bumped_to = round(self_energy, 3)
        else:
            # Seed self context if absent.
            self.store.set_emotional_context(
                "self",
                0.7,
                0.2,
                0.3,
                note=f"seeded: interaction with {person}",
            )
            self_bumped_to = 0.7

        # 4. Record an event noting the interaction.
        event_id = self.record_event(
            source="interaction",
            kind="refresh_from_interaction",
            payload={
                "person": person,
                "energy": energy,
                "valence": valence,
                "intensity": intensity,
                "note": note,
                "self_energy_bumped_to": self_bumped_to,
                "timestamp": timestamp,
            },
        )

        # 5. Return the updated context for `person` + summary.
        updated = self.store.get_emotional_context(person)
        return {
            "person": person,
            "energy": updated.energy if updated else energy,
            "valence": updated.valence if updated else valence,
            "intensity": updated.intensity if updated else intensity,
            "note": updated.note if updated else note,
            "self_energy_bumped_to": self_bumped_to,
            "event_id": event_id,
            "timestamp": timestamp,
        }

    # ------------------------------------------------------------------ #
    # Limbic staging queue (Pillar 2 — discovery layer)
    # ------------------------------------------------------------------ #
    #
    # The limbic processor (tiny model / pattern matcher) writes *candidates*
    # here. It NEVER writes to attention items directly. The heartbeat is the
    # judgement layer: it reviews pending candidates and promotes/dismisses.
    # Propose → dispose. Activity detection here; importance judgement upstream.

    def add_candidate(
        self,
        source_file: str,
        session_id: Optional[str],
        matched_keys: list,
        excerpt: str,
        activity_score: float,
        signals: list,
        enrichment_status: str = "regex_only",
        enrichment_error: Optional[str] = None,
        pertinency_score: float = 0.0,
        pertinency_reasoning: Optional[str] = None,
        speaker_role: Optional[str] = None,
    ) -> int:
        """Enqueue a limbic discovery candidate. Returns the candidate id.
        speaker_role: 'user' (principal turn — protected signal, never
        self-generated) | 'assistant' (Anima's own output) | 'toolResult'."""
        return self.store.add_candidate(
            source_file=source_file,
            session_id=session_id,
            matched_keys=matched_keys,
            excerpt=excerpt,
            activity_score=activity_score,
            signals=signals,
            enrichment_status=enrichment_status,
            enrichment_error=enrichment_error,
            pertinency_score=pertinency_score,
            pertinency_reasoning=pertinency_reasoning,
            speaker_role=speaker_role,
        )

    def get_pending_candidates(self, limit: int = 20,
                               oldest_first: bool = False) -> list:
        return self.store.get_pending_candidates(
            limit=limit, oldest_first=oldest_first)

    def get_candidate(self, candidate_id: int):
        return self.store.get_candidate(candidate_id)

    # --- capacitor quarantine (Intake Capacitor v1, 2026-11-29) ------- #

    def quarantine_candidate(
        self,
        session_id: Optional[str],
        speaker_role: Optional[str],
        excerpt: str,
        rule_id: str,
        rules_version: int,
    ) -> int:
        """Record a deterministically-dropped toolResult row (paper trail
        for the capacitor's silence). Returns the quarantine row id."""
        return self.store.quarantine_candidate(
            session_id=session_id,
            speaker_role=speaker_role,
            excerpt=excerpt,
            rule_id=rule_id,
            rules_version=rules_version,
        )

    def get_quarantined(self, limit: int = 100, rule_id: Optional[str] = None) -> list:
        return self.store.get_quarantined(limit=limit, rule_id=rule_id)

    def quarantine_count(self, rule_id: Optional[str] = None) -> int:
        return self.store.quarantine_count(rule_id=rule_id)

    def purge_quarantine(self, older_than_days: int = 28) -> int:
        """Delete quarantined rows older than the retention window (28d
        default). Caller decides when — no cron wired."""
        return self.store.purge_quarantine(older_than_days=older_than_days)

    def promote_candidate(
        self, candidate_id: int, promoted_to: str = "attention"
    ) -> bool:
        """Mark a candidate promoted (the heartbeat touches matched attention
        items separately via touch_attention). Returns False if no such id.

        Salience grading (build §3 + §2.9): when `promoted_to` names an
        existing attention item and the candidate's pertinency is trusted
        (LLM-enriched), the item's salience_base is graded from pertinency
        (0.6→0.5 … 1.0→0.7 cap, machinery_enriched). Unenriched
        candidates leave the item's base unchanged (fail-open).
        """
        ok = self.store.set_candidate_status(
            candidate_id, status="promoted", promoted_to=promoted_to
        )
        if ok and promoted_to != "attention":
            cand = self.get_candidate(candidate_id)
            graded = self._salience_base_for_candidate(cand)
            target = self.get_attention(promoted_to) if graded is not None else None
            if target is not None:
                self.store.upsert_attention(
                    key=promoted_to,
                    label=target.label,
                    kind=target.kind,
                    boost=True,
                    salience_base=graded,
                    evidence_class="machinery_enriched",
                )
        return ok

    def dismiss_candidate(self, candidate_id: int) -> bool:
        """Mark a candidate dismissed — not worth acting on."""
        return self.store.set_candidate_status(
            candidate_id, status="dismissed", promoted_to=None
        )

    def mark_candidate_reviewed(self, candidate_id: int, note: str = "") -> bool:
        """Mark a candidate as reviewed by the Action Loop but left pending.
        This tags it so the dashboard can show it's been considered."""
        return self.store.set_candidate_status(
            candidate_id, status="reviewed", promoted_to=note or None
        )

    def link_candidate_events(self, candidate_id: int, source_file: str) -> int:
        """Link a newly created candidate to recent events from the same source.
        Returns number of links created."""
        return self.store.link_candidate_events(candidate_id, source_file)

    def get_candidate_events(self, candidate_id: int) -> list:
        """Return event rows linked to a candidate."""
        return self.store.get_candidate_events(candidate_id)

    def mark_candidates_reviewed(self, candidate_ids: list[int], note: str = "") -> int:
        """Batch-mark candidates as reviewed. Returns count updated."""
        if not candidate_ids:
            return 0
        now = _now_iso()
        with self.store._conn() as conn:
            cur = conn.executemany(
                "UPDATE intake_candidates SET status='reviewed', "
                "processed_at=?, promoted_to=? WHERE id=? AND status='pending'",
                [(now, note or None, cid) for cid in candidate_ids],
            )
            return cur.rowcount or 0

    def get_reviewed_candidates(self, limit: int = 50) -> list:
        """Fetch recently reviewed candidates for dashboard display."""
        return self.store.get_reviewed_candidates(limit=limit)

    def update_candidate_verdict(
        self,
        candidate_id: int,
        cortical_verdict: Optional[str] = None,
        cortical_reasoning: Optional[str] = None,
        alignment: Optional[str] = None,
    ) -> bool:
        """Update the cortical verdict fields on a candidate."""
        return self.store.update_candidate_verdict(
            candidate_id, cortical_verdict,
            cortical_reasoning, alignment,
        )

    def get_recent_candidates_for_item(
        self, item_key: str, hours: float = 4.0,
    ) -> list:
        """Return candidates from the last `hours` hours that matched this item.

        Used by the AgentAssessor to see fresh stimulus even if the note
        field hasn't been updated yet."""
        return self.store.get_recent_candidates_for_item(item_key, hours=hours)

    # Age threshold for auto-dismissing unreviewed candidates.
    CANDIDATE_STALE_HOURS = 48
    # Activity score above which an unmatched candidate is flagged as a
    # potential new attention item (new-topic detection).
    NEW_TOPIC_MIN_SCORE = 0.7
    # Batch size when paging through the pending queue.
    _CANDIDATE_PAGE = 500
    # Leak fix 2026-11-30: get_new_topic_candidates must never scan more
    # than this many pending rows per call (pagination dedupe + hard cap).
    _NEW_TOPIC_MAX_SCAN_ROWS = 5000
    # Excerpt prefix length used for dedup grouping.
    _DEDUP_PREFIX = 200
    # Time window (in hours) for session-based clustering of new-topic
    # candidates. Candidates from the same session within this window
    # are grouped together even if their excerpt prefixes differ.
    _SESSION_CLUSTER_HOURS = 2

    def _dismiss_candidate_ids(self, ids: list[int], reason: str = "stale") -> int:
        """Batch-dismiss candidates by id. Returns count actually dismissed.
        `reason` is recorded in promoted_to (reused column for free text)."""
        if not ids:
            return 0
        now = _now_iso()
        with self.store._conn() as conn:
            cur = conn.executemany(
                "UPDATE intake_candidates SET status='dismissed', "
                "processed_at=?, promoted_to=? WHERE id=? AND status='pending'",
                [(now, reason, cid) for cid in ids],
            )
            return cur.rowcount or 0

    # ------------------------------------------------------------------ #
    # Verifier enforcement (2026-12-01 overhaul, Phase A-II)
    # ------------------------------------------------------------------ #

    @staticmethod
    def _overlay_for(candidate) -> Optional[dict]:
        """The parsed assoc_verified overlay, or None when absent or
        unparsable. None means NO VERDICT — the fail-open HOLD case
        (uncertain -> KEEP, never a silent drop). A parsed overlay with
        an empty verified list IS a verdict: everything was rejected."""
        raw = getattr(candidate, "assoc_verified_json", None)
        if not raw:
            return None
        try:
            v = json.loads(raw)
        except (ValueError, TypeError):
            return None
        return v if isinstance(v, dict) else None

    def _audit_append(self, kind: str, payload: dict) -> None:
        """Append one record to data/assoc-audit.jsonl — the association
        training corpus (verifier rejections, gate verdicts, main-session
        corrections; replaces the dual-judge disagreement ledger). Best
        effort: an audit write failure logs loudly and never breaks the
        decision it documents."""
        try:
            path = self._db_path.parent / "assoc-audit.jsonl"
            rec = {"ts": _now_iso(), "kind": kind, **payload}
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception as exc:  # noqa: BLE001 — audit never breaks the flow
            logger.warning("assoc-audit append failed (%s): %s", kind, exc)

    @staticmethod
    def _excerpt_key(excerpt: str) -> str:
        """Normalize an excerpt for dedup grouping."""
        return (excerpt or "").lower().strip()[: Presence._DEDUP_PREFIX]

    @staticmethod
    def _session_cluster_key(session_id: Optional[str], created_at: str) -> str:
        """Build a cluster key from session_id + 2-hour time bucket.

        Candidates from the same session within the same 2-hour window
        get the same key, so they can be grouped as one workstream
        even if their excerpt prefixes differ.
        """
        if not session_id:
            # No session_id — fall back to a unique key (no clustering).
            return f"nosession:{created_at}"
        try:
            ts = _parse_iso(created_at).timestamp()
            bucket = int(ts // (Presence._SESSION_CLUSTER_HOURS * 3600))
            return f"{session_id}:{bucket}"
        except (ValueError, TypeError):
            return f"{session_id}:unknown"

    def review_candidates(self, limit: Optional[int] = None,
                          dry_run: bool = False) -> dict:
        """Sweep the pending staging queue for the heartbeat.

        Performs (idempotent and safe to call every heartbeat):
          1. Pages through pending candidates (ALL by default; `limit`
              caps the batch — the cadence-safe drain, finding #8: 37k
              pending must move in bounded bites, not one hour-long sweep).
          2. Auto-dismisses candidates older than CANDIDATE_STALE_HOURS.
          3. Deduplicates by excerpt prefix (first _DEDUP_PREFIX chars):
               keeps the highest-score representative per group, dismisses
               the rest with reason='dedup'.
          4. Verifier-enforced bucketing (2026-12-01 overhaul): the
              assoc_verified overlay is BLOCKING — survivors split into:
             - matched:        overlay-verified keys only (verified subset;
                               partial prunes proceed without the pruned keys)
             - verifier_rejected: every candidate key judged unrelated ->
                                dismissed with reason='verifier_rejected'
             - verifier_held:  no verdict yet / malformed overlay -> left
                                pending (fail-open KEEP), counted
             - new_topic:       unmatched, score >= NEW_TOPIC_MIN_SCORE
             - middle:          everything else unmatched (left pending)

        `dry_run=True` computes everything and writes NOTHING — the
        would-be dismissal counts land in `would_dismiss_age` /
        `would_dismiss_dup` (finding #8: the drainer's --dry-run must
        be honestly dry, sweep included).

        Returns a dict the heartbeat can reason over without re-querying:

            {
              "pending_count": int,            # count BEFORE the sweep
              "processed": int,                # total seen this sweep
              "auto_dismissed_age": int,
              "auto_dismissed_dup": int,
              "would_dismiss_age": int,        # dry-run only
              "would_dismiss_dup": int,        # dry-run only
              "verifier_rejected": int,        # overlay enforcement (A-II)
              "verifier_held": int,            # no overlay yet — held (A-II)
              "gate_bucket": int,              # unmatched high-score groups → gate
              "high_score": int,                # bucket counts among survivors
              "medium_score": int,
              "low_score": int,
              "matched": [...],                 # survivors with matched_keys
              "new_topic_candidates": [...],     # survivors, unmatched, high score
              "candidates": [...],               # remaining middle-ground survivors
            }

        Each `new_topic_candidates` entry is a group dict:
            {
              "representative_excerpt": str,
              "representative_id": int,
              "candidate_ids": [int, ...],
              "max_score": float,
              "signals": [str, ...],
              "sample_count": int,
              "first_seen": str,
              "last_seen": str,
            }
        """
        now = datetime.now(timezone.utc)
        now_ts = now.timestamp()
        stale_cutoff_iso = (now - timedelta(hours=self.CANDIDATE_STALE_HOURS)).strftime(
            "%Y-%m-%dT%H:%M:%S.%fZ"
        )

        # ---- 1. Page through pending candidates -------------------------- #
        # A bounded batch (limit set) drains OLDEST-FIRST (FIFO) — the
        # fair drain: the stale sweep then dismisses the ancient rows
        # and the queue actually shrinks. The default unbounded sweep
        # keeps the score-DESC order (heartbeat's "what matters now").
        oldest_first = limit is not None
        all_pending: list = []
        page_size = self._CANDIDATE_PAGE
        while True:
            page = self.get_pending_candidates(
                limit=page_size, oldest_first=oldest_first)
            if not page:
                break
            all_pending.extend(page)
            if limit is not None and len(all_pending) >= limit:
                all_pending = all_pending[:limit]
                break
            if len(page) < page_size:
                break
            # If the store ever returns exactly page_size repeatedly with the
            # same rows (e.g. an indexing quirk), guard against infinite loop.
            if len(page) < len(all_pending):
                break

        pending_count_before = len(all_pending)

        # ---- 2. Age-based auto-dismissal ------------------------------- #
        stale_ids = []
        survivors: list = []
        for c in all_pending:
            try:
                age_ts = _parse_iso(c.created_at).timestamp()
            except (ValueError, TypeError):
                # Unparseable timestamp — treat as not stale (be safe).
                survivors.append(c)
                continue
            if age_ts < (now_ts - self.CANDIDATE_STALE_HOURS * 3600):
                stale_ids.append(c.id)
            else:
                survivors.append(c)
        auto_dismissed_age = 0
        would_dismiss_age = len(stale_ids)
        if not dry_run:
            auto_dismissed_age = self._dismiss_candidate_ids(
                stale_ids, reason="stale")

        # ---- 3. Dedup by excerpt prefix --------------------------------- #
        groups: dict[str, list] = {}
        for c in survivors:
            key = self._excerpt_key(c.excerpt)
            groups.setdefault(key, []).append(c)

        dedup_survivors: list = []
        dup_ids: list[int] = []
        for key, members in groups.items():
            if len(members) == 1:
                dedup_survivors.append(members[0])
                continue
            # Keep highest-score member; dismiss the rest as dups.
            members.sort(key=lambda x: x.activity_score, reverse=True)
            dedup_survivors.append(members[0])
            dup_ids.extend(m.id for m in members[1:])
        auto_dismissed_dup = 0
        would_dismiss_dup = len(dup_ids)
        if not dry_run:
            auto_dismissed_dup = self._dismiss_candidate_ids(
                dup_ids, reason="dedup")

        # ---- 4. Verifier-enforced bucketing (2026-12-01 overhaul) ------ #
        # The assoc_verified overlay is BLOCKING: raw matched_keys are
        # recall-lean candidates (regex + Kai at intake), not verdicts —
        # promotion may only touch keys the precision layer verified.
        #   verdict present, >=1 verified key -> matched (verified subset)
        #   verdict present, 0 verified keys  -> dismissed 'verifier_rejected'
        #   no verdict / malformed overlay    -> HOLD (fail-open KEEP:
        #                                        stays pending, counted,
        #                                        logged — never a drop)
        verifier_rejected = 0
        verifier_held = 0
        rejected_ids: list = []
        rejection_records: list = []
        matched: list = []
        unmatched: list = []
        for c in dedup_survivors:
            if not c.matched_keys:
                unmatched.append(c)
                continue
            overlay = self._overlay_for(c)
            verified_raw = overlay.get("verified") if overlay else None
            if not isinstance(verified_raw, list):
                # No verdict yet (or malformed) — hold the row for the
                # next verifier pass. It stays pending and re-offers.
                verifier_held += 1
                continue
            raw_keys = set(c.matched_keys or [])
            verified = [k for k in verified_raw if k in raw_keys]
            if not verified:
                # Every candidate key explicitly judged unrelated — a
                # negative VERDICT: close the row with the reason
                # stamped (no-silent-drops law) and audit it.
                rejected_ids.append(c.id)
                verifier_rejected += 1
                rejection_records.append({
                    "row_id": c.id,
                    "keys": list(raw_keys),
                    "pruned": [k for k in verified_raw
                               if k not in raw_keys] or list(raw_keys),
                    "confidence": (overlay or {}).get("confidence") or {},
                })
                continue
            # Partial prune ok: the row proceeds on the verified subset
            # only — pruned keys are dead, they never touch items.
            c.matched_keys = verified
            matched.append(c)
        if rejected_ids:
            self._dismiss_candidate_ids(
                rejected_ids, reason="verifier_rejected")
            for rec in rejection_records:
                self._audit_append("verifier_rejected", rec)

        new_topic_raw = [
            c for c in unmatched if c.activity_score >= self.NEW_TOPIC_MIN_SCORE
        ]
        middle = [c for c in unmatched if c.activity_score < self.NEW_TOPIC_MIN_SCORE]

        # Group new_topic candidates using session-based clustering.
        #
        # Two-pass approach:
        #   Pass 1: Group by session_id + 2-hour time bucket. Candidates
        #           from the same session within 2 hours are likely part of
        #           the same workstream, even if their excerpt prefixes
        #           differ ("Done!", "5 GB!", "Rufus is launched!" are
        #           all steps in one laptop setup session).
        #   Pass 2: Any candidates without a session_id fall back to
        #           excerpt-prefix grouping (the original behavior).
        #
        # This dramatically reduces singleton groups — instead of 70+
        # singletons, the reviewer sees a handful of workstream clusters
        # with meaningful sample_counts, making it much easier to judge
        # whether something is a genuine ongoing topic vs a transient event.
        new_topic_groups: dict[str, dict] = {}
        for c in new_topic_raw:
            # Use session-based cluster key as primary grouping.
            gkey = self._session_cluster_key(c.session_id, c.created_at)
            if gkey not in new_topic_groups:
                new_topic_groups[gkey] = {
                    "representative_excerpt": c.excerpt,
                    "representative_id": c.id,
                    "candidate_ids": [],
                    "max_score": c.activity_score,
                    "signals": set(),
                    "sample_count": 0,
                    "first_seen": c.created_at,
                    "last_seen": c.created_at,
                    "session_id": c.session_id,
                    "excerpts": [],  # Collect all excerpts for context.
                }
            g = new_topic_groups[gkey]
            g["candidate_ids"].append(c.id)
            g["max_score"] = max(g["max_score"], c.activity_score)
            g["signals"].update(c.signals or [])
            g["sample_count"] += 1
            g["excerpts"].append(c.excerpt[:150])
            if c.created_at < g["first_seen"]:
                g["first_seen"] = c.created_at
            if c.created_at > g["last_seen"]:
                g["last_seen"] = c.created_at
            # Promote the highest-score excerpt to representative.
            if c.activity_score > g["max_score"] or (
                c.activity_score == g["max_score"] and g["representative_id"] == c.id
            ):
                g["representative_excerpt"] = c.excerpt
                g["representative_id"] = c.id

        new_topic_list = []
        for g in new_topic_groups.values():
            g["signals"] = sorted(g["signals"])
            # If the group has multiple excerpts, build a composite
            # representative that shows the breadth of the workstream.
            # This helps the nightly agent see "this is a multi-step
            # project" instead of a single fragmentary message.
            if g["sample_count"] > 1 and len(g.get("excerpts", [])) > 1:
                excerpts_preview = g["excerpts"][:3]
                g["representative_excerpt"] = (
                    f"[{g['sample_count']} messages from same session] "
                    f"{g['representative_excerpt'][:200]} "
                    f"| Also: {excerpts_preview[1][:100]}... "
                    f"| Also: {excerpts_preview[2][:100]}..."
                    if len(excerpts_preview) >= 3
                    else f"[{g['sample_count']} messages from same session] "
                    f"{' | '.join(e[:100] for e in excerpts_preview)}"
                )
            # Clean up internal-only field before returning.
            g.pop("excerpts", None)
            g.pop("session_id", None)
            new_topic_list.append(g)

        # Score buckets among ALL survivors (matched + new_topic + middle)
        all_survivors = matched + new_topic_raw + middle
        high = sum(1 for c in all_survivors if c.activity_score >= 0.7)
        medium = sum(1 for c in all_survivors if 0.5 <= c.activity_score < 0.7)
        low = sum(1 for c in all_survivors if c.activity_score < 0.5)

        # Mark "middle" candidates as reviewed — they've been through the
        # sweep, don't match existing items, and don't warrant promotion.
        # This tags them on the dashboard so we know they were considered.
        middle_ids = [c.id for c in middle]
        if middle_ids:
            self.mark_candidates_reviewed(middle_ids, note="reviewed by conveyor sweep")

        # Also mark matched candidates as reviewed — they touched an existing
        # attention item, and the heartbeat will touch that item separately.
        matched_ids = [c.id for c in matched]
        if matched_ids:
            self.mark_candidates_reviewed(
                matched_ids,
                note=f"matched to {', '.join(set(k for c in matched for k in (c.matched_keys or [])))}",
            )

        return {
            "pending_count": pending_count_before,
            "processed": len(all_pending),
            "auto_dismissed_age": auto_dismissed_age,
            "auto_dismissed_dup": auto_dismissed_dup,
            "would_dismiss_age": would_dismiss_age,
            "would_dismiss_dup": would_dismiss_dup,
            # Verifier-enforcement counts (2026-12-01 overhaul, A-II):
            # rejected = closed with 'verifier_rejected'; held = no
            # verdict yet, left pending for the next verifier pass.
            "verifier_rejected": verifier_rejected,
            "verifier_held": verifier_held,
            # Unmatched high-score groups headed to the new-item gate
            # (the gate bucket — siblings over the one pending queue).
            "gate_bucket": len(new_topic_list),
            "high_score": high,
            "medium_score": medium,
            "low_score": low,
            "matched": matched,
            "new_topic_candidates": new_topic_list,
            "candidates": middle,
        }

    # ------------------------------------------------------------------ #
    # New-topic promotion (Pillar 2 → Pillar 3 bridge)
    # ------------------------------------------------------------------ #
    #
    # The heartbeat reviews `review_candidates().new_topic_candidates` and
    # decides which unmatched high-score groups represent genuinely new
    # topics worth tracking. It then calls `promote_new_topic()` to create
    # a fresh attention item keyed to the new topic.

    def promote_new_topic(
        self,
        key: str,
        label: str,
        kind: str = "project",
        note: Optional[str] = None,
        keywords: Optional[list[str]] = None,
        decay_tau: int = DEFAULT_DECAY_TAU,
        source_candidate_id: Optional[int] = None,
    ) -> bool:
        """Create a new attention item from an unmatched limbic candidate.

        Wraps `add_attention` with sensible defaults for promoted topics:
          - metadata.keywords is set so future limbic matches land in the
            matched bucket instead of regenerating as new-topic candidates.
          - source_refs marks the promotion provenance.
          - If `source_candidate_id` is given, that candidate is marked
            promoted (so it leaves the pending queue).

        Returns True if the item was created/refreshed. Returns False only
        if the underlying upsert failed (rare — add_attention is void).
        """
        metadata = {
            "origin": "limbic",  # DEDUP design §2 provenance
            "keywords": keywords or [],
            "provenance": "limbic_promotion",  # legacy tag (kept for compat)
        }
        # Salience grading (build §3): the funnel's pertinency judgment
        # carries into the item's starting salience (0.6→0.5 … 1.0→0.7 cap,
        # see graded_salience_base + the §2.9 machinery_enriched ceiling).
        # Only LLM-enriched pertinency is trusted — regex_only candidates
        # fail open at the class ceiling (0.7, §2.9 2026-11-18: promotion
        # is machinery evidence, never a 1.0 pin; an enrichment outage
        # must not zero/demote promotions — 2026-09-07 principle).
        salience_base = None
        evidence_class = "judged_touch"
        if source_candidate_id is not None:
            graded = self._salience_base_for_candidate(
                self.get_candidate(source_candidate_id)
            )
            salience_base = (
                graded
                if graded is not None
                else ceiling_for_class("machinery_enriched")
            )
            evidence_class = "machinery_enriched"
        self.add_attention(
            key=key,
            label=label,
            kind=kind,
            note=note,
            source_refs=["limbic_promotion"],
            decay_tau=decay_tau,
            metadata=metadata,
            salience_base=salience_base,
            evidence_class=evidence_class,
        )
        if source_candidate_id is not None:
            self.promote_candidate(source_candidate_id, promoted_to=key)
        # S5 briefing stage (2026-11-25): promotion enriches the item
        # into a structured brief BEFORE planning — the brief, not the
        # raw note, becomes the planner's goal-derivation input. The
        # linked candidate's excerpt rides along as context. Best-effort
        # by contract: any failure degrades to source='note_only' (the
        # under-briefed watch line owns visibility) and NEVER breaks
        # the promotion itself.
        try:
            from briefing import ensure_brief
            linked = None
            if source_candidate_id is not None:
                cand = self.get_candidate(source_candidate_id)
                if cand is not None and (cand.excerpt or "").strip():
                    linked = cand.excerpt.strip()[:600]
            item = self.get_attention(key)
            if item is not None:
                ensure_brief(self.store, item, linked_context=linked)
        except Exception as ex:  # noqa: BLE001 — promotion must not fail
            logger.warning(
                "briefing stage skipped for %s: %s", key, ex
            )
        return True

    def get_new_topic_candidates(
        self,
        group_min_score: float = 0.7,
        include_queued: bool = False,
    ) -> list[dict]:
        """Return unmatched pending candidates with activity_score >=
        `group_min_score`, grouped by session-based clustering.

        With `include_queued=True` (new-item gate v1.1), candidates
        parked as status='queued' — groups the gate dual-approved while
        the active board was full — re-enter the evaluation set so they
        can be promoted when the board has room. Cluster grouping
        reunites them with any same-session pending rows.

        Each group is a dict:
            {
              "representative_excerpt": str,
              "representative_id": int,
              "candidate_ids": [int, ...],
              "max_score": float,
              "signals": [str, ...],
              "sample_count": int,
              "first_seen": str,
              "last_seen": str,
            }

        This is a convenience query — `review_candidates()` already returns
        the same grouping (in `new_topic_candidates`). Use this method when
        you want ONLY the new-topic view without running the full sweep
        (e.g. for the TUI or an ad-hoc heartbeat prompt).
        """
        # Page through pending and filter. HARD BOUNDS (2026-11-30 leak fix):
        # the store's get_pending_candidates has no offset — calling it
        # repeatedly with the same limit returns the SAME rows forever.
        # With pending >= _CANDIDATE_PAGE the old loop never terminated and
        # all_pending grew without bound (14:23 cycle: 34MB -> 87GB in 37min,
        # oom-killed). Dedupe by id, stop when a page yields nothing new, and
        # hard-cap pages. Memory now bounded by MAX_SCAN_ROWS.
        all_pending: list = []
        seen_ids: set = set()
        max_pages = max(1, self._NEW_TOPIC_MAX_SCAN_ROWS // self._CANDIDATE_PAGE)
        for _page in range(max_pages):
            page = self.get_pending_candidates(limit=self._CANDIDATE_PAGE)
            if not page:
                break
            new_rows = [c for c in page if c.id not in seen_ids]
            if not new_rows:
                break  # pagination is not advancing — same rows again
            seen_ids.update(c.id for c in new_rows)
            all_pending.extend(new_rows)
            if len(page) < self._CANDIDATE_PAGE:
                break
        if include_queued:
            # Queue re-entry (v1.1): parked groups compete again for
            # promotion once the board has room. Bounded by the store's
            # re-entry cap; a failure here must never break evaluation.
            try:
                all_pending.extend(self.store.get_queued_candidates())
            except Exception as ex:  # noqa: BLE001
                logger.warning(
                    "get_new_topic_candidates: queue re-entry skipped: %s",
                    ex)

        unmatched_high = [
            c
            for c in all_pending
            if not c.matched_keys and c.activity_score >= group_min_score
        ]

        groups: dict[str, dict] = {}
        for c in unmatched_high:
            gkey = self._session_cluster_key(c.session_id, c.created_at)
            if gkey not in groups:
                groups[gkey] = {
                    "representative_excerpt": c.excerpt,
                    "representative_id": c.id,
                    "candidate_ids": [],
                    "max_score": c.activity_score,
                    "signals": set(),
                    "sample_count": 0,
                    "first_seen": c.created_at,
                    "last_seen": c.created_at,
                    "excerpts": [],
                }
            g = groups[gkey]
            g["candidate_ids"].append(c.id)
            g["max_score"] = max(g["max_score"], c.activity_score)
            g["signals"].update(c.signals or [])
            g["sample_count"] += 1
            g["excerpts"].append(c.excerpt[:150])
            if c.created_at < g["first_seen"]:
                g["first_seen"] = c.created_at
            if c.created_at > g["last_seen"]:
                g["last_seen"] = c.created_at
            if c.activity_score >= g["max_score"]:
                g["representative_excerpt"] = c.excerpt
                g["representative_id"] = c.id

        out = []
        for g in groups.values():
            g["signals"] = sorted(g["signals"])
            if g["sample_count"] > 1 and len(g.get("excerpts", [])) > 1:
                excerpts_preview = g["excerpts"][:3]
                g["representative_excerpt"] = (
                    f"[{g['sample_count']} messages from same session] "
                    f"{g['representative_excerpt'][:200]} "
                    f"| Also: {excerpts_preview[1][:100]}... "
                    f"| Also: {excerpts_preview[2][:100]}..."
                    if len(excerpts_preview) >= 3
                    else f"[{g['sample_count']} messages from same session] "
                    f"{' | '.join(e[:100] for e in excerpts_preview)}"
                )
            g.pop("excerpts", None)
            out.append(g)
        # Highest-score groups first.
        out.sort(key=lambda g: g["max_score"], reverse=True)
        return out

    # ------------------------------------------------------------------ #
    # Completion — resolve + log
    # ------------------------------------------------------------------ #

    def resolve_with_log(self, key: str, closure_note: str) -> bool:
        """Resolve an attention item AND record a structured event capturing
        the closure. The heartbeat (or any caller with filesystem access)
        is responsible for writing the closure note to the Episodic Log
        markdown file; this method only records the structured event so the
        closure is queryable from the DB.

        Fix 2 (canonical state): the closure note is ALSO appended to the
        attention item's note, so the item row itself carries its closure
        story. The event write is unchanged (both projections now agree).

        Returns False if the key didn't exist.
        """
        ok = self.resolve_attention(key)
        if ok:
            # Canonical state: closure lands on the item row too.
            # Finding #2 (2026-11-24): a failed closure-note append is no
            # longer swallowed — the event payload records
            # note_written=False so the DB event never claims both
            # projections agree when the note projection lost the story.
            note_written = True
            try:
                self.set_note(key, f"[resolved] {closure_note}", mode="append")
            except Exception as ex:  # noqa: BLE001
                note_written = False
                print(
                    f"[presence] WARNING: closure-note append failed for "
                    f"{key}: {ex}",
                    file=sys.stderr,
                )
            self.record_event(
                source="aael",
                kind="attention_resolved",
                payload={
                    "key": key,
                    "closure_note": closure_note,
                    "timestamp": _now_iso(),
                    "note_written": note_written,
                },
            )
        return ok

    # ------------------------------------------------------------------ #
    # Maintenance + bridging to file layer
    # ------------------------------------------------------------------ #

    def _resolve_max_active_items(self) -> Optional[int]:
        """Effective active-set cap: explicit constructor param wins,
        then the 'max_active_items' state_meta key, then the class
        default. Malformed meta values fall through to the default."""
        if self._max_active_items is not None:
            return self._max_active_items
        raw = self.store.get_meta("max_active_items")
        if raw is not None:
            try:
                return int(raw)
            except (TypeError, ValueError):
                pass  # malformed override — fall through to the default
        return self.MAX_ACTIVE_ITEMS

    def enforce_active_cap(self) -> list[str]:
        """Enforce the active-set cap (2026-09-16 de-saturation, Fix 3):
        demote lowest-live-salience ACTIVE items to 'fading' until the
        ACTIVE count is within MAX_ACTIVE_ITEMS. Nothing is resolved or
        deleted; touch_attention() reactivates a demoted item. Returns
        the demoted keys in demotion order."""
        cap = self._resolve_max_active_items()
        if cap is None or cap <= 0:
            return []  # cap disabled
        return self.store.enforce_active_cap(cap)

    def decay_pass(self) -> dict:
        """Run the salience decay sweep, then enforce the active-set cap.
        Heartbeat calls this each tick. Returns a summary dict; the cap
        outcome is reported as `demoted` (count) and `demoted_keys`
        (lowest live salience first) — always present, empty when the
        cap doesn't bind."""
        summary = self.store.decay_pass()
        demoted = self.enforce_active_cap()
        summary["demoted_keys"] = demoted
        summary["demoted"] = len(demoted)
        return summary

    def snapshot(self) -> str:
        """Render the live state as a markdown brief.
        Caller (heartbeat) writes this to memory/Anima Report.md (root-canonical since 2026-10-01)."""
        return self.store.snapshot_markdown()

    def write_snapshot(self, path: Path | str | None = None) -> Path:
        """Convenience: render + write to a file. Returns the path.

        path omitted → memory/Anima Report.md (root-canonical destination the
        heartbeat lanes already document). Fixes recurring
        "missing 1 required positional argument: 'path'" TypeError when
        callers invoke write_snapshot() bare (AAL 2026-10-24 cycle 1610).
        """
        if path is None:
            path = Path("memory/Anima Report.md")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.snapshot(), encoding="utf-8")
        return path

    def set_attention_label(self, key: str, new_label: str) -> bool:
        """Label freshness (workorder 2026-11-13 §2.3): the retitle verb's
        state write — label only, never salience_base or note. Returns
        False if the key doesn't exist."""
        return self.store.set_attention_label(key, new_label)

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #

    @property
    def db_path(self) -> Path:
        return self._db_path

    def __repr__(self) -> str:
        return f"<Presence db={self._db_path}>"


# Convenience module-level singleton for quick interactive use.
_default: Optional[Presence] = None


def get_default() -> Presence:
    global _default
    if _default is None:
        _default = Presence()
    return _default
