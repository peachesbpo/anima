"""
PPS State Store — SQLite foundation for the Peach Presence Suit.

Single-database, additive schema across all four pillars:
  - Pillar 3 (Persistent Active State): state_meta, attention_items,
    emotional_context, texture_samples
  - Pillar 1 (Ambient Awareness):  events  (ingress queue)
  - Pillar 7 (Cross-Channel Threading): threads, thread_links

Design notes:
  - WAL journal mode so the TUI can poll while presence.py writes.
  - ISO-8601 UTC timestamps everywhere; durations are seconds.
  - JSON columns (metadata / payload / source_refs / relations) carry
    pillar-extensible structured data without schema migrations.
  - Salience decays exponentially: salience = base * exp(-age / tau).
    `touch()` resets last_touched and restores salience to 1.0.
  - No external dependencies. stdlib sqlite3 + pathlib only.
"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

SCHEMA_VERSION = 10
DEFAULT_DECAY_TAU = 3 * 24 * 3600  # 3 days in seconds; salience halflife ~2.08 days

# --------------------------------------------------------------------------- #
# Salience write governance (workorder 2026-11-18 §2.2 — Michael's design
# inversion: govern the WRITE SURFACE, not the triggers)
# --------------------------------------------------------------------------- #
# Closed vocabulary of evidence classes — the ONLY things that can change
# salience. Every salience_base write must flow through
# StateStore.set_salience(), which refuses (returns False, gap-logs) any
# level above the caller's class ceiling, regardless of caller.
EVIDENCE_CLASS_CEILINGS: dict[str, float] = {
    "judged_touch": 1.0,        # deliberate agent/human engagement
    "machinery_enriched": 0.7,  # LLM-enriched / assoc-verified real signal
    "machinery_keyword": 0.5,   # keyword-overlap-only hit
    "self_reference": 0.0,      # Anima's own output — records last_seen only
}
# Float comparison tolerance for ceiling enforcement (a level exactly AT
# the ceiling is allowed; only strictly-above is a violation).
SALIENCE_CEILING_EPS = 1e-9


def ceiling_for_class(evidence_class: str) -> float:
    """Ceiling for an evidence class; ValueError on an unknown class."""
    try:
        return EVIDENCE_CLASS_CEILINGS[evidence_class]
    except KeyError:
        raise ValueError(
            f"unknown evidence class: {evidence_class!r} "
            f"(closed vocabulary: {sorted(EVIDENCE_CLASS_CEILINGS)})"
        ) from None

# Note hygiene (DEDUP_TRACE 2026-08-29 §5): at most this many timestamped
# stimulus excerpts are kept in a note's rolling timeline. Older excerpts
# fall off as new ones are prepended (base note text is never dropped by
# this cap — only truncation at 500 chars can remove it).
MAX_NOTE_EXCERPTS = 3

# Matches our own timestamped excerpt prefix: '[2026-08-31 09:17] ...'
_EXCERPT_PREFIX_RE = re.compile(r"^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}\] ")

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _now_ts() -> float:
    return datetime.now(timezone.utc).timestamp()


def _parse_iso(s: str) -> datetime:
    # tolerate trailing Z
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return datetime.fromisoformat(s)


def _note_stamp() -> str:
    """Compact UTC stamp for timestamped note excerpts: '2026-08-31 09:17'."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")


def _compose_touched_note(
    new_note: str, existing: str, max_excerpts: int = MAX_NOTE_EXCERPTS,
    excerpt_max: int = 300,
) -> str:
    """Compose a touched note: timestamp the new stimulus excerpt and keep
    at most `max_excerpts` timestamped excerpts in the rolling timeline
    (DEDUP design §5 — prevents transcript fragments from piling up).

    Existing segments are split on ' | '. Segments carrying our timestamp
    prefix count as excerpts (newest first, since we prepend); segments
    without one are base note text and are always kept.

    Bug fix (2026-10-07): empty/whitespace-only new_note values used to
    stamp bare '[YYYY-MM-DD HH:MM]' prefixes into notes (limbic auto-touch
    with zero-length excerpts). An empty new_note now composes to the
    existing note unchanged — the touch still happens, but no contentless
    excerpt is recorded.

    Finding #14 (2026-11-24): the new excerpt is capped at
    `excerpt_max` chars (per-excerpt bound, not a whole-note slice) —
    the caller then bounds the TOTAL with _trim_note_to_len, which
    drops oldest dated segments first and never eats the base text or
    chops the newest segment mid-sentence.
    """
    if not (new_note or "").strip():
        return existing or ""
    entry = f"[{_note_stamp()}] {new_note[:excerpt_max]}"
    segments = [s for s in existing.split(" | ") if s] if existing else []
    dated = [s for s in segments if _EXCERPT_PREFIX_RE.match(s)]
    undated = [s for s in segments if not _EXCERPT_PREFIX_RE.match(s)]
    kept = dated[: max(0, max_excerpts - 1)]
    return " | ".join([entry, *kept, *undated])


def _strip_note_stamp(segment: str) -> str:
    """Strip our timestamp stamp (and optional writer tag) from a note
    segment, leaving the raw content. '[2026-10-11 14:02] [aal] text' →
    'text'; 'text' → 'text'. Used by append_note() duplicate detection."""
    out = segment.strip()
    if _EXCERPT_PREFIX_RE.match(out):
        out = _EXCERPT_PREFIX_RE.sub("", out, count=1).strip()
        # Optional writer tag right after the stamp: '[aal] text'.
        if re.match(r"^\[[^\]]+\]\s+", out):
            out = re.sub(r"^\[[^\]]+\]\s+", "", out, count=1).strip()
    return out


def _trim_note_to_len(note: str, max_len: int) -> str:
    """Fit a ' | '-separated note within max_len by dropping the OLDEST
    timestamped segments first. Base (undated) segments and the newest
    segment always survive."""
    if len(note) <= max_len:
        return note
    segments = [s for s in note.split(" | ") if s]
    dated_idx = [
        i for i, s in enumerate(segments) if _EXCERPT_PREFIX_RE.match(s)
    ]
    newest = len(segments) - 1
    # Drop oldest dated segments (never the newest line) until it fits.
    for i in dated_idx:
        if len(" | ".join(segments)) <= max_len:
            break
        if i == newest:
            break
        segments[i] = None  # type: ignore[assignment]
    kept = [s for s in segments if s]
    return " | ".join(kept)[:max_len]


def _trim_keep_new(composed: str, new_part: str, max_len: int,
                   new_at_head: bool) -> str:
    """Bound a composed note while keeping the NEW content segment whole
    (finding #13, 2026-11-24). Segments split on ' | '; the segment
    carrying `new_part` is protected. Trimming order: partial-trim the
    boundary (oldest-end) segment when that suffices, then whole-segment
    drops oldest-first — from the head in append layout (oldest first),
    from the tail in prepend layout (newest first). If the new content
    alone exceeds max_len it still lands whole: the note grows once and
    the old segments absorb all the trimming."""
    if len(composed) <= max_len:
        return composed
    segments = [s for s in composed.split(" | ") if s]
    needle = new_part.strip()
    prot = None
    if needle:
        for i, seg in enumerate(segments):
            if needle in seg:
                prot = i  # last match wins (append: newest at the end)
    if prot is None:
        return composed[:max_len]

    def joined() -> str:
        return " | ".join(segments)

    # 1. Partial trim of the boundary (oldest-end) segment when that
    #    alone suffices — keeps the newer part of it (chronological
    #    continuity with the protected content).
    boundary = len(segments) - 1 if new_at_head else 0
    over = len(joined()) - max_len
    if boundary != prot and 0 < over <= len(segments[boundary]):
        if new_at_head:
            segments[boundary] = segments[boundary][over:]
        else:
            segments[boundary] = segments[boundary][:len(segments[boundary]) - over]
        return joined()

    # 2. Whole-segment drops from the oldest end.
    while len(joined()) > max_len and len(segments) > 1:
        drop = len(segments) - 1 if new_at_head else 0
        if drop == prot:
            break
        segments.pop(drop)
        if drop < prot:
            prot -= 1
    return joined()


def _json_dumps(v: Any) -> str:
    return (
        json.dumps(v, ensure_ascii=False, separators=(",", ":"))
        if v is not None
        else None
    )


def _json_loads(s: Optional[str]) -> Any:
    if not s:
        return None
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return None


# --------------------------------------------------------------------------- #
# Dataclasses — lightweight row models
# --------------------------------------------------------------------------- #


@dataclass
class AttentionItem:
    key: str
    label: str
    kind: str  # project | conversation | waiting | thread | custom
    salience: float  # 0.0 - 1.0 (decayed value, not raw)
    status: str  # active | fading | resolved
    note: Optional[str]
    source_refs: list
    last_touched: str
    created_at: str
    decay_tau: int
    metadata: dict
    owner: str = "peaches"  # peaches | michael | peachling | system
    # Seam contract (AAL spec §2.5 rule 2): source of the most recent touch.
    # 'auto_touch' = scripted Layer 1 (weight-0 for salience); 'judged_touch'
    # = AAL/human Layer 2 (full engagement weight). NULL = pre-taxonomy row.
    touch_source: Optional[str] = None

    def age_seconds(self) -> float:
        return _now_ts() - _parse_iso(self.last_touched).timestamp()


@dataclass
class EmotionalContext:
    scope: str  # "self" | "michael" | extensible
    energy: float  # 0.0 - 1.0
    valence: float  # -1.0 (heavy) .. +1.0 (light)
    intensity: float  # 0.0 - 1.0
    note: Optional[str]
    updated_at: str


@dataclass
class TextureSample:
    scope: str
    energy: float
    valence: float
    intensity: float
    note: Optional[str]
    taken_at: str


@dataclass
class Event:
    id: int
    source: str  # pillar-2 watcher name, e.g. "file_watcher"
    kind: str  # "new_file" | "channel_msg" | "calendar" | ...
    payload: dict
    surfaced: bool
    created_at: str

    def get(self, key: str, default=None):
        """Dict-style access so legacy callers that treat events as dicts
        (e.g. inline cron-session code doing ev.get('id')) keep working.
        Added 2026-11-02 after 3x AttributeError in report-cron surfacing path."""
        return getattr(self, key, default)


@dataclass
class Thread:
    thread_id: str
    title: str
    scope: str  # "discord:dm" | "discord:channel:ID" | "session:ID" ...
    last_active: str
    metadata: dict


@dataclass
class ThreadLink:
    from_id: str
    to_id: str
    relation: str  # continues | references | same_topic
    note: Optional[str]
    created_at: str


@dataclass
class IntakeCandidate:
    id: int
    source_file: str
    session_id: Optional[str]
    matched_keys: list
    excerpt: str
    activity_score: float
    signals: list
    status: str  # pending | reviewed | promoted | dismissed | error
    processed_at: Optional[str]
    promoted_to: Optional[str]
    created_at: str
    enrichment_status: str = "regex_only"  # regex_only | enriched | error
    enrichment_error: Optional[str] = None
    speaker_role: Optional[str] = None  # user | assistant | toolResult
    assoc_verified_json: Optional[str] = None  # GLM verifier verdict
    limbic_pertinency_score: float = 0.0
    limbic_pertinency_reasoning: Optional[str] = None
    cortical_verdict: Optional[str] = None
    cortical_reasoning: Optional[str] = None
    alignment: Optional[str] = None


@dataclass
class ItemBrief:
    """Structured brief for one attention item (S5, 2026-11-25).

    Generated at promotion (only when missing); the brief — not the
    raw note — is the planner's goal-derivation input. source:
    'llm' = derived by the briefing LLM; 'note_only' = fallback (the
    raw note, flagged like S1's goal_source — under-briefed items are
    surfaced in the digest watch line)."""
    item_key: str
    objective: str
    scope: Optional[str]
    done_when: Optional[str]
    constraints: list  # list[str]
    source: str  # 'llm' | 'note_only'
    created_at: str
    updated_at: str


@dataclass
class PlanPhase:
    """The plan's intelligence — how we'll approach this specific item
    and what we need (S6, 2026-11-26).

    The `plans` table survives as infrastructure (plan_items linkage,
    close_plan lifecycle, plan_history archive, review_plans loop);
    strategy lives here. One row per plan (1:1; no FK — close_plan
    must never be blocked, an orphaned phase is harmless: every
    consumer joins through plans/plan_items).

    source: 'llm' = derived by the planning LLM; 'fallback' = the
    minimal honest phase (the plan's current_step as the sole known
    approach — never fabricated specificity).

    derived_from_brief_updated_at: the item_briefs.updated_at value
    this phase was derived FROM. If the brief is later revised, its
    updated_at moves; planning.plan_phase_stale() compares the two and
    any mismatch flags the phase for re-derivation — the mechanical
    form of Michael's recalibration rule (brief changed → downstream
    parts know they must re-derive; nothing re-derives until the cycle
    touches it).
    """
    plan_id: str
    methods: list          # list[dict] {name, approach, why}
    resources: list        # list[dict] {name, check, binding, state}
    dependencies: list     # list[dict] {kind, target, note}
    commitments: list      # list[str]
    source: str            # 'llm' | 'fallback'
    derived_from_brief_updated_at: Optional[str]
    created_at: str
    updated_at: str


@dataclass
class Goal:
    """The Goal layer — what done looks like (S7, 2026-11-26).

    Michael's five-layer decomposition: Brief → Goal → Plan phase →
    Step phase → Actions. The Goal reads from the brief; the plan
    phase and step phase read from it. Item-keyed (1:1; no FK).

    Rehomes plans.goal / success_check / goal_source (the old plans
    table is decommissioned at cutover); goal_source keeps the S1
    semantics ('llm' | 'template') — template goals are flagged and
    become moot after decommission.

    derived_from_brief_updated_at: the recalibration anchor — a brief
    revision flags this goal for re-derivation.
    """
    item_key: str
    goal: str
    success_check: Optional[str]
    goal_source: str            # 'llm' | 'template'
    derived_from_brief_updated_at: Optional[str]
    created_at: str
    updated_at: str


@dataclass
class StepPhase:
    """The Step phase — takes the plan phase's output and orders the
    actions needed (S7, 2026-11-26).

    The ordering IS this layer's job: steps is an ORDERED list with
    explicit 1-based positions, and progress lives HERE (state per
    step), never in a rewritten pointer string.

    Each step: {position, name, approach, traces_to,
    binding_dependencies, done_evidence, state, done_at}.
    - traces_to: which plan-phase dependency or method this step
      serves (ordering justification — no orphan steps)
    - binding_dependencies: plan-phase dependencies gating this step
    - done_evidence: what observed fact closes the step (feeds
      outcome honesty)
    - state: pending | in_progress | done | blocked; done_at stamps
      the done transition (loop-guard progression input)

    source: 'llm' = derived by the step-phase LLM; 'fallback' = the
    minimal honest phase (the plan phase's first method as the sole
    known step — never fabricated ordering).

    derived_from_plan_phase_updated_at: the plan_phases.updated_at
    value this phase was derived FROM; a plan-phase revision flags
    this step phase for re-derivation (recalibration cascade).
    """
    plan_id: str
    steps: list            # list[dict], ORDERED
    source: str            # 'llm' | 'fallback'
    derived_from_plan_phase_updated_at: Optional[str]
    created_at: str
    updated_at: str


# --------------------------------------------------------------------------- #
# Schema (additive across pillars)
# --------------------------------------------------------------------------- #

SCHEMA_SQL = f"""
PRAGMA user_version = {SCHEMA_VERSION};

-- Pillar 3 ---------------------------------------------------------------
CREATE TABLE IF NOT EXISTS state_meta (
    key         TEXT PRIMARY KEY,
    value       TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS attention_items (
    key           TEXT PRIMARY KEY,
    label         TEXT NOT NULL,
    kind          TEXT NOT NULL,
    salience_base REAL NOT NULL DEFAULT 1.0,   -- boosted value on last touch
    status        TEXT NOT NULL DEFAULT 'active',
    note          TEXT,
    source_refs   TEXT,                          -- JSON array of strings
    last_touched  TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    decay_tau     INTEGER NOT NULL DEFAULT {DEFAULT_DECAY_TAU},
    metadata      TEXT,                           -- JSON
    owner         TEXT NOT NULL DEFAULT 'peaches',
    touch_source  TEXT,                           -- 'auto_touch' | 'judged_touch' (§2.5)
    last_auto_touch TEXT                          -- last scripted touch (auto touches never move last_touched)
);
CREATE INDEX IF NOT EXISTS idx_attention_status ON attention_items(status);
CREATE INDEX IF NOT EXISTS idx_attention_last   ON attention_items(last_touched);

-- Briefing stage (S5, 2026-11-25): the structured brief a promoted
-- item carries into planning. One row per item (briefs are 1:1 with
-- items; no FK — delete_attention must never be blocked by a brief,
-- and an orphaned brief is harmless: every consumer joins through
-- attention_items). constraints is a JSON array of strings.
CREATE TABLE IF NOT EXISTS item_briefs (
    item_key    TEXT PRIMARY KEY,
    objective   TEXT NOT NULL,
    scope       TEXT,
    done_when   TEXT,
    constraints TEXT,                             -- JSON array of strings
    source      TEXT NOT NULL DEFAULT 'note_only',  -- 'llm' | 'note_only'
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

-- Plan phase (S6, 2026-11-26): the plan's INTELLIGENCE — how we'll
-- approach this specific item and what we need. The plans table keeps
-- its infrastructure role (plan_items, close_plan lifecycle,
-- plan_history); strategy lives here. One row per plan (1:1; no FK —
-- close_plan must never be blocked, an orphaned phase is harmless:
-- every consumer joins through plans/plan_items).
-- methods:      JSON array of dicts: name, approach, why
-- resources:    JSON array of dicts: name, check, binding, state;
--               state in unverified | verified | failed (default
--               unverified); a binding=true resource whose state is
--               failed BLOCKS the plan
-- dependencies: JSON array of dicts: kind, target, note; kind in
--               internal | external — what the future steps
--               sequencer orders by
-- commitments:  JSON array of strings — scope exclusions + constraint
--               locks hardened into plan-level promises
CREATE TABLE IF NOT EXISTS plan_phases (
    plan_id      TEXT PRIMARY KEY,
    item_key     TEXT,                            -- keys to attention_items.key (post-S7 cutover)
    methods      TEXT,
    resources    TEXT,
    dependencies TEXT,
    commitments  TEXT,
    source       TEXT NOT NULL DEFAULT 'fallback',  -- 'llm' | 'fallback'
    derived_from_brief_updated_at TEXT,             -- staleness anchor vs item_briefs.updated_at
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);

-- Goals (S7, 2026-11-26): the Goal is its OWN layer per Michael's
-- five-layer decomposition (Brief → Goal → Plan phase → Step phase →
-- Actions). Item-keyed (1:1; no FK — an orphaned goal is harmless:
-- every consumer goes through attention_items). goal_source carries
-- the old plans.goal_source semantics ('llm' | 'template') so S1's
-- flagging philosophy survives the layer split; template goals are
-- moot after the old-infrastructure decommission.
-- derived_from_brief_updated_at is the recalibration anchor: a brief
-- revision flags the goal for re-derivation.
CREATE TABLE IF NOT EXISTS goals (
    item_key    TEXT PRIMARY KEY,
    goal        TEXT NOT NULL,
    success_check TEXT,
    goal_source TEXT NOT NULL DEFAULT 'llm',  -- 'llm' | 'template'
    derived_from_brief_updated_at TEXT,       -- staleness anchor vs item_briefs.updated_at
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

-- Step phases (S7, 2026-11-26): takes the plan phase's output and
-- ORDERS the actions needed. The ordering IS this layer's job —
-- position 1..N is explicit, progress lives HERE (state per step),
-- never in a rewritten pointer string. One row per plan (1:1; no FK —
-- orphaned step phases are harmless; phase keys to item after the
-- old-infrastructure decommission, same as plan_phases).
-- steps: JSON array of ordered dicts:
--   position             1-based order (normalized on write)
--   name                 short imperative
--   approach             what doing this step looks like (inherits
--                        plan phase tailoring)
--   traces_to            which plan-phase dependency or method this
--                        step serves — ordering justification, no
--                        orphan steps
--   binding_dependencies plan-phase dependencies that gate this step
--   done_evidence        what observed fact closes this step (feeds
--                        outcome honesty)
--   state                pending | in_progress | done | blocked
--   done_at              ISO stamp when state moved to done (loop-
--                        guard progression input)
CREATE TABLE IF NOT EXISTS step_phases (
    plan_id      TEXT PRIMARY KEY,
    item_key     TEXT,                            -- keys to attention_items.key (post-S7 cutover)
    steps        TEXT,
    source       TEXT NOT NULL DEFAULT 'fallback',  -- 'llm' | 'fallback'
    derived_from_plan_phase_updated_at TEXT,         -- staleness anchor vs plan_phases.updated_at
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS emotional_context (
    scope      TEXT PRIMARY KEY,
    energy     REAL NOT NULL DEFAULT 0.5,
    valence    REAL NOT NULL DEFAULT 0.0,
    intensity  REAL NOT NULL DEFAULT 0.3,
    note       TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS texture_samples (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    scope     TEXT NOT NULL,
    energy    REAL NOT NULL,
    valence   REAL NOT NULL,
    intensity REAL NOT NULL,
    note      TEXT,
    taken_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_texture_scope_time ON texture_samples(scope, taken_at);

-- Pillar 1 ---------------------------------------------------------------
CREATE TABLE IF NOT EXISTS events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    source     TEXT NOT NULL,
    kind       TEXT NOT NULL,
    payload    TEXT,                              -- JSON
    surfaced   INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_surfaced ON events(surfaced, created_at);

-- Pillar 7 ---------------------------------------------------------------
CREATE TABLE IF NOT EXISTS threads (
    thread_id   TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    scope       TEXT NOT NULL,
    last_active TEXT NOT NULL,
    metadata    TEXT
);
CREATE INDEX IF NOT EXISTS idx_threads_scope ON threads(scope);

CREATE TABLE IF NOT EXISTS thread_links (
    from_id    TEXT NOT NULL,
    to_id      TEXT NOT NULL,
    relation   TEXT NOT NULL,
    note       TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (from_id, to_id, relation)
);
CREATE INDEX IF NOT EXISTS idx_links_from ON thread_links(from_id);
CREATE INDEX IF NOT EXISTS idx_links_to   ON thread_links(to_id);

-- Pillar 2 (Limbic) ------------------------------------------------------
CREATE TABLE IF NOT EXISTS intake_candidates (
    id                       INTEGER PRIMARY KEY AUTOINCREMENT,
    source_file              TEXT NOT NULL,
    session_id               TEXT,
    matched_keys             TEXT,                      -- JSON array of matched attention item keys
    excerpt                  TEXT,
    activity_score           REAL NOT NULL DEFAULT 0.0,
    signals                  TEXT,                      -- JSON array of matched signal names
    status                   TEXT NOT NULL DEFAULT 'pending',
    processed_at             TEXT,
    promoted_to              TEXT,
    created_at               TEXT NOT NULL,
    enrichment_status        TEXT NOT NULL DEFAULT 'regex_only',
    enrichment_error         TEXT,
    limbic_pertinency_score  REAL NOT NULL DEFAULT 0.0,
    limbic_pertinency_reasoning TEXT,
    cortical_verdict         TEXT,
    cortical_reasoning       TEXT,
    alignment                TEXT
);
CREATE INDEX IF NOT EXISTS idx_candidates_status ON intake_candidates(status);
CREATE INDEX IF NOT EXISTS idx_candidates_created ON intake_candidates(created_at);

-- Intake Capacitor v1 (2026-11-29, Michael GO): quarantine for
-- deterministically dropped toolResult rows. Silence with a paper trail —
-- a dropped row never reaches embedding, the LLM enricher, or
-- intake_candidates, but every drop is recorded here with the rule that
-- fired and the rulebook version that dropped it. 28d retention via
-- purge_quarantine() (caller decides when; deliberately NOT cron-wired).
CREATE TABLE IF NOT EXISTS capacitor_quarantine (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT,
  speaker_role TEXT,
  excerpt TEXT,
  rule_id TEXT NOT NULL,
  rules_version INTEGER NOT NULL,
  created_at TEXT DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_quarantine_created ON capacitor_quarantine(created_at);

-- Event ↔ Candidate linkage (many-to-many join) -------------------------
-- Links limbic discovery candidates to the events that originated from
-- the same source file (see DESIGN_event_candidate_linkage.md). Enables
-- the Action Loop to trace a candidate back to its raw stimulus.
CREATE TABLE IF NOT EXISTS candidate_events (
    candidate_id  INTEGER NOT NULL,
    event_id       INTEGER NOT NULL,
    match_reason   TEXT NOT NULL
        CHECK(match_reason IN ('same_source_file',
                               'same_email_message_id',
                               'time_proximity')),
    created_at     TEXT NOT NULL,
    PRIMARY KEY (candidate_id, event_id),
    FOREIGN KEY (candidate_id) REFERENCES intake_candidates(id),
    FOREIGN KEY (event_id) REFERENCES events(id)
);
CREATE INDEX IF NOT EXISTS idx_candidate_events_event ON candidate_events(event_id);

-- Touch de-flood ledger (build §3 / retro F1) ----------------------------
-- Remembers the last time a (candidate-stream, item) pair caused an
-- attention touch. The candidate stream is identified by the source
-- file basename (the stable identity of the candidate_events stream
-- for that file) or by an 'auto-touch:<topic>' sentinel for keyword
-- touches. touch_attention_fresh() consults this ledger so machinery
-- touches only fire on FRESH signal — a new candidate event since the
-- pair's last touch — and at most once per review cycle.
CREATE TABLE IF NOT EXISTS candidate_item_touches (
    item_key      TEXT NOT NULL,
    source_key    TEXT NOT NULL,
    last_touched  TEXT NOT NULL,
    PRIMARY KEY (item_key, source_key)
);

-- Pillar 2 (post-S7 cutover): the old plans / plan_items / plan_history
-- tables are DECOMMISSIONED (dropped on live 2026-11-26, Michael GO
-- 18:36). The Goal is its own layer (goals, item-keyed); strategy lives
-- in plan_phases; the order of attack lives in step_phases. Both phase
-- tables key to attention_items.key via item_key (plan_id is a
-- legacy-named alias: pre-cutover rows keep their old UUIDs, new rows
-- carry the item key in both columns).
"""


# --------------------------------------------------------------------------- #
# Step-state machine (S8, spec §3)
# --------------------------------------------------------------------------- #

class IllegalStepTransition(Exception):
    """A step-state write violated the transition matrix (spec §3).
    `done` is terminal — the no-rewrite law: done steps never lose
    done_evidence/done_at, and progress is never reset by a write."""


# Legal step-state transitions. done is terminal (same-state no-op only).
# pending→done is the fast-complete path (the advance executor completes
# an unactivated step when the work is observed done); blocked→done is
# the manual-resolution path. Moving to done REQUIRES done_evidence
# (enforced in update_step_state).
_STEP_TRANSITIONS = {
    "pending": {"pending", "in_progress", "done", "blocked"},
    "in_progress": {"pending", "done", "blocked"},
    "blocked": {"pending", "done"},
    "done": {"done"},  # terminal — same-state no-op only
}


# --------------------------------------------------------------------------- #
# StateStore
# --------------------------------------------------------------------------- #


class StateStore:
    """Low-level SQLite accessor. presence.py is the public API."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    # --- connection ------------------------------------------------------ #

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=5.0,
            isolation_level=None,  # autocommit; we use explicit txns below
        )
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(SCHEMA_SQL)
            # Idempotent column migrations for existing DBs created before
            # the current SCHEMA_VERSION.  SQLite has no ADD COLUMN IF NOT
            # EXISTS, so we check PRAGMA table_info first.

            # --- intake_candidates: enrichment columns (v2) --- #
            cand_cols = {
                row["name"]
                for row in conn.execute(
                    "PRAGMA table_info(intake_candidates)"
                ).fetchall()
            }
            if "enrichment_status" not in cand_cols:
                conn.execute(
                    "ALTER TABLE intake_candidates "
                    "ADD COLUMN enrichment_status TEXT NOT NULL DEFAULT 'regex_only'"
                )
            if "enrichment_error" not in cand_cols:
                conn.execute(
                    "ALTER TABLE intake_candidates ADD COLUMN enrichment_error TEXT"
                )

            # --- intake_candidates: pertinency + cortical columns (v5) --- #
            if "limbic_pertinency_score" not in cand_cols:
                conn.execute(
                    "ALTER TABLE intake_candidates "
                    "ADD COLUMN limbic_pertinency_score REAL NOT NULL DEFAULT 0.0"
                )
            if "limbic_pertinency_reasoning" not in cand_cols:
                conn.execute(
                    "ALTER TABLE intake_candidates "
                    "ADD COLUMN limbic_pertinency_reasoning TEXT"
                )
            if "speaker_role" not in cand_cols:
                # 2026-10-19 rewire (Michael-approved): role-aware intake.
                # 'user' rows are principal turns — NEVER self-generated;
                # 'assistant' rows are Anima's own output.
                conn.execute(
                    "ALTER TABLE intake_candidates "
                    "ADD COLUMN speaker_role TEXT"
                )
            if "assoc_verified_json" not in cand_cols:
                # GLM verifier output (union-then-verify): verified keys,
                # idk keys, pruned keys — as JSON. Set by assoc_verifier.
                conn.execute(
                    "ALTER TABLE intake_candidates "
                    "ADD COLUMN assoc_verified_json TEXT"
                )
            if "cortical_verdict" not in cand_cols:
                conn.execute(
                    "ALTER TABLE intake_candidates "
                    "ADD COLUMN cortical_verdict TEXT"
                )
            if "cortical_reasoning" not in cand_cols:
                conn.execute(
                    "ALTER TABLE intake_candidates "
                    "ADD COLUMN cortical_reasoning TEXT"
                )
            if "alignment" not in cand_cols:
                conn.execute(
                    "ALTER TABLE intake_candidates "
                    "ADD COLUMN alignment TEXT"
                )

            # --- attention_items: owner column (v4) --- #
            attn_cols = {
                row["name"]
                for row in conn.execute(
                    "PRAGMA table_info(attention_items)"
                ).fetchall()
            }
            if "owner" not in attn_cols:
                conn.execute(
                    "ALTER TABLE attention_items "
                    "ADD COLUMN owner TEXT NOT NULL DEFAULT 'peaches'"
                )

            # --- attention_items: seam-contract touch taxonomy (§2.5) --- #
            # Additive + rollback-safe: dropping both columns restores
            # pre-spec behavior.
            if "touch_source" not in attn_cols:
                conn.execute(
                    "ALTER TABLE attention_items ADD COLUMN touch_source TEXT"
                )
            if "last_auto_touch" not in attn_cols:
                conn.execute(
                    "ALTER TABLE attention_items ADD COLUMN last_auto_touch TEXT"
                )

            # --- plan_phases / step_phases: item_key (S7 cutover) --- #
            # The live DB got item_key via the cutover migration; fresh
            # DBs get it from SCHEMA_SQL. The guard makes this a no-op
            # everywhere it already exists.
            for _t in ("plan_phases", "step_phases"):
                _cols = {
                    row["name"]
                    for row in conn.execute(
                        f"PRAGMA table_info({_t})").fetchall()
                }
                if "item_key" not in _cols:
                    conn.execute(
                        f"ALTER TABLE {_t} ADD COLUMN item_key TEXT")

    # --- state_meta ------------------------------------------------------ #

    def get_meta(self, key: str) -> Optional[str]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT value FROM state_meta WHERE key=?", (key,)
            ).fetchone()
            return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO state_meta(key, value, updated_at) VALUES(?,?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, "
                "updated_at=excluded.updated_at",
                (key, value, _now_iso()),
            )

    def all_meta(self) -> dict[str, str]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT key, value FROM state_meta ORDER BY key"
            ).fetchall()
            return {r["key"]: r["value"] for r in rows}

    # --- attention ------------------------------------------------------- #

    def upsert_attention(
        self,
        key: str,
        label: str,
        kind: str,
        note: Optional[str] = None,
        source_refs: Optional[list] = None,
        decay_tau: int = DEFAULT_DECAY_TAU,
        metadata: Optional[dict] = None,
        boost: bool = True,
        owner: str = "peaches",
        salience_base: Optional[float] = None,
        evidence_class: str = "judged_touch",
    ) -> None:
        """Create or refresh an attention item.

        §2.9 salience write governance (2026-11-18): the upsert itself
        writes only identity fields — the INSERT stamps touch_source
        with the evidence class and leaves salience_base at the schema
        default; the ON CONFLICT branch touches neither salience_base
        nor last_touched. When `boost` is set, the salience write routes
        through set_salience() (the single write surface) with this
        call's evidence class.

        `salience_base` (build §3 salience grading): when provided, the
        boost writes this base instead of the default 1.0. Promotion
        paths pass a pertinency-graded value so the limbic funnel's
        judgment carries forward. A level above the evidence class's
        ceiling is gap-logged and clamped to the ceiling — a row can
        never be born above its class ceiling (the scrub would flag it;
        set_salience's refusal semantics guard the direct path).

        None keeps the legacy 1.0 default (judged class: deliberate
        creation).
        """
        ceiling = ceiling_for_class(evidence_class)
        level = salience_base if salience_base is not None else 1.0
        write_level = level
        if level > ceiling + SALIENCE_CEILING_EPS:
            # Pre-choke guard: gap-log the violation and clamp so a row
            # can never be born (or boosted) above its class ceiling.
            from aal_digest import append_gap_log

            append_gap_log({
                "kind": "salience_ceiling_refused",
                "item_key": key,
                "evidence_class": evidence_class,
                "attempted_level": round(float(level), 6),
                "ceiling": ceiling,
                "path": "upsert_attention",
                "note": "§2.9: above-ceiling upsert clamped to the class "
                        "ceiling (creation guard — rows are never born "
                        "above ceiling)",
            })
            write_level = ceiling
        now = _now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO attention_items
                  (key, label, kind, status, note, source_refs,
                   last_touched, created_at, decay_tau, metadata, owner,
                   touch_source)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(key) DO UPDATE SET
                  label=excluded.label,
                  kind=excluded.kind,
                  note=COALESCE(excluded.note, attention_items.note),
                  source_refs=COALESCE(excluded.source_refs, attention_items.source_refs),
                  metadata=COALESCE(excluded.metadata, attention_items.metadata),
                  decay_tau=excluded.decay_tau,
                  owner=COALESCE(NULLIF(excluded.owner, 'peaches'), attention_items.owner),
                  status='active'
                """,
                (
                    key,
                    label,
                    kind,
                    "active",
                    note,
                    _json_dumps(source_refs),
                    now,
                    now,
                    decay_tau,
                    _json_dumps(metadata),
                    owner,
                    evidence_class,
                ),
            )
        if boost and evidence_class != "self_reference":
            # The ONLY salience write: through the §2.9 choke point
            # (refreshes last_touched, stamps touch_source, reactivates).
            self.set_salience(key, write_level, evidence_class)

    def set_salience(
        self,
        key: str,
        level: float,
        evidence_class: str,
        note: Optional[str] = None,
    ) -> bool:
        """THE single write surface for `salience_base` (workorder
        2026-11-18 §2.1 — salience write governance).

        Every salience change in the system routes through this method:

          - Enforces the per-class ceiling (EVIDENCE_CLASS_CEILINGS): a
            class can never write above its ceiling, regardless of
            caller. An above-ceiling level is REFUSED (returns False)
            and gap-logged to data/aal-gap-log.jsonl.
          - Stamps touch_source with the evidence class, so the weekly
            scrub invariant can verify provenance: any row at
            salience_base=1.0 whose touch_source isn't 'judged_touch'
            is a violation.
          - machinery_* classes also stamp last_auto_touch (scripted
            evidence); judged_touch never writes the auto marker.
          - self_reference (ceiling 0.0) is a weight-0 marker write:
            touch_source + last_auto_touch only — it records last_seen
            and never touches salience, the decay clock, status, or
            note.

        `note` (optional, machinery + judged classes) is prepended as a
        timestamped stimulus excerpt — the same rolling-timeline
        semantics as touch_attention(note=...).

        Returns True on a successful write, False when the key doesn't
        exist or the level was refused above the class ceiling.
        """
        ceiling = ceiling_for_class(evidence_class)
        now = _now_iso()

        if evidence_class == "self_reference":
            # Weight-0 marker: attention-about-attention is recorded,
            # never weighted (§2.2 class table).
            with self._conn() as conn:
                cur = conn.execute(
                    """
                    UPDATE attention_items
                    SET touch_source='self_reference', last_auto_touch=?
                    WHERE key=?
                    """,
                    (now, key),
                )
                return cur.rowcount > 0

        if level > ceiling + SALIENCE_CEILING_EPS:
            # Choke-point refusal: log and decline — the write never lands.
            from aal_digest import append_gap_log

            append_gap_log({
                "kind": "salience_ceiling_refused",
                "item_key": key,
                "evidence_class": evidence_class,
                "attempted_level": round(float(level), 6),
                "ceiling": ceiling,
                "note": "§2.9: write above the class ceiling refused — "
                        "find the caller and grade it to the class ceiling",
            })
            return False

        composed: Optional[str] = None
        if note is not None and (note or "").strip():
            with self._conn() as conn:
                row = conn.execute(
                    "SELECT note FROM attention_items WHERE key=?", (key,)
                ).fetchone()
                if row is None:
                    return False
            # Finding #14 (2026-11-24): bound the TOTAL note with
            # _trim_note_to_len (drops oldest dated segments first,
            # keeps base text + newest segment whole) instead of a raw
            # [:500] slice that chopped mid-segment and ate the base
            # note the docstring promises to preserve.
            composed = _trim_note_to_len(
                _compose_touched_note(note, row["note"] or ""), 2000,
            )

        stamp_auto = evidence_class != "judged_touch"
        set_cols = ["salience_base=?", "last_touched=?", "status='active'",
                    "touch_source=?"]
        params: list = [level, now, evidence_class]
        if stamp_auto:
            set_cols.append("last_auto_touch=?")
            params.append(now)
        if composed is not None:
            set_cols.append("note=?")
            params.append(composed)
        params.append(key)
        with self._conn() as conn:
            cur = conn.execute(
                f"UPDATE attention_items SET {', '.join(set_cols)} WHERE key=?",
                params,
            )
            return cur.rowcount > 0

    def touch_attention(
        self,
        key: str,
        note: Optional[str] = None,
        source: str = "judged_touch",
    ) -> bool:
        """Touch an item (boost salience to 1.0, reset clock).

        Seam-contract touch taxonomy (AAL spec §2.5 rule 2):

          - source='judged_touch' (default): Layer 2 engagement — AAL touch
            verb, human/agent deliberate action. Full weight: salience
            restored to 1.0, decay clock reset, status reactivated,
            touch_source stamped 'judged_touch'.

          - source='auto_touch': Layer 1 scripted touch. Weight-0 for
            engagement by law: salience_base, last_touched, status and
            note are left UNTOUCHED (the decay formula therefore weights
            auto touches at exactly 0 — scripted liveness can no longer
            pin items at 1.0). Only touch_source='auto_touch' and
            last_auto_touch are recorded, so Layer-1 probes can still see
            mechanical freshness.

        If note is provided (judged touches only), it is PREPENDED to the
        existing note with a ' | ' separator as a timestamped stimulus
        excerpt, creating a rolling timeline of recent stimuli. At most
        MAX_NOTE_EXCERPTS timestamped excerpts are kept (DEDUP design §5 —
        older excerpts fall off as new ones arrive); base note text is
        preserved. The combined note is truncated to 500 chars so it
        doesn't grow unbounded — oldest entries fall off the end.

        §2.9 governance: the judged write routes through set_salience()
        (the single salience write surface) with evidence class
        'judged_touch' — semantics byte-identical (full 1.0, clock reset,
        reactivate, judged stamp, no auto marker).
        """
        if source not in ("auto_touch", "judged_touch"):
            raise ValueError(f"invalid touch source: {source!r}")
        if source == "auto_touch":
            # Weight-0 marker: record the scripted touch, mutate nothing
            # the decay formula reads. An auto touch must never pin an
            # item's salience (§2.5 rule 2 / acceptance criterion 6).
            now = _now_iso()
            with self._conn() as conn:
                cur = conn.execute(
                    """
                    UPDATE attention_items
                    SET touch_source='auto_touch', last_auto_touch=?
                    WHERE key=?
                    """,
                    (now, key),
                )
                return cur.rowcount > 0
        # judged_touch — full-weight deliberate engagement (§2.5 rule 2).
        # The salience write flows through the §2.9 choke point.
        return self.set_salience(key, 1.0, "judged_touch", note=note)

    def machinery_touch(
        self,
        key: str,
        salience_base: float,
        note: Optional[str] = None,
        evidence_class: str = "machinery_enriched",
    ) -> bool:
        """Graded machinery touch (2026-09-16 salience de-saturation, Fix 1;
        rewired through the §2.9 choke point 2026-11-18).

        Machinery evidence (FTS keyword hits, keyword mentions, LLM-
        enriched matches) is weaker than deliberate human/agent action, so
        it writes the caller's graded restore level exactly as given —
        never higher. `evidence_class` selects the §2.2 ceiling
        ('machinery_enriched' 0.7 / 'machinery_keyword' 0.5): the write
        flows through set_salience(), which refuses anything above the
        class ceiling and stamps touch_source with the class.

        The decay clock resets and status becomes 'active' (same
        reactivate-a-faded-item semantics as touch_attention). Note
        handling matches touch_attention(note=...): prepend as a
        timestamped excerpt in the rolling timeline.

        The deliberate full-touch path remains touch_attention() — its
        semantics are unchanged. Returns False if the key doesn't exist
        or the level was refused above the class ceiling.
        """
        return self.set_salience(key, salience_base, evidence_class, note=note)

    def set_attention_note(
        self,
        key: str,
        note: str,
        mode: str = "replace",
        max_len: int = 500,
    ) -> bool:
        """Canonical explicit note update (Fix 2: attention item is the
        single source of truth for its own descriptive state).

        Modes:
          - "replace": note becomes exactly `note` (truncated to max_len)
          - "prepend": new + ' | ' + existing (rolling timeline, newest
            first — matches touch_attention(note=...) semantics)
          - "append":  existing + ' | ' + new (oldest first)

        Updates last_touched (a note write IS a state change) but does
        NOT boost salience or reactivate status — use touch_attention()
        for that. Returns False if the item doesn't exist.
        """
        if mode not in ("replace", "prepend", "append"):
            raise ValueError(f"invalid note mode: {mode!r}")
        now = _now_iso()
        with self._conn() as conn:
            row = conn.execute(
                "SELECT note FROM attention_items WHERE key=?", (key,)
            ).fetchone()
            if row is None:
                return False
            existing = row["note"] or ""
            if mode == "replace":
                new_note = note[:max_len]
            else:
                if mode == "prepend":
                    new_note = f"{note} | {existing}" if existing else note
                else:  # append
                    new_note = f"{existing} | {note}" if existing else note
                # Finding #13 (2026-11-24): the NEW content lands whole;
                # the bound trims OLD segments (oldest first). The old
                # raw new_note[:max_len] chopped the tail — which in
                # append mode IS the new line — losing the end of every
                # closure note once existing+new crossed max_len.
                new_note = _trim_keep_new(
                    new_note, note, max_len,
                    new_at_head=(mode == "prepend"),
                )
            conn.execute(
                "UPDATE attention_items SET note=?, last_touched=? WHERE key=?",
                (new_note, now, key),
            )
            return True

    def set_attention_label(self, key: str, new_label: str) -> bool:
        """Canonical explicit label update (label freshness workorder
        2026-11-13 §2.3 — the `retitle` verb's state write).

        Writes ONLY the label: last_touched refreshes (a label write IS a
        state change), status reactivates, touch_source stamps
        'judged_touch' (Layer 2 engagement — same taxonomy as
        touch_attention). Deliberately does NOT touch `salience_base` or
        `note` — a retitle must never become a salience-pinning side door
        (§2.5 rule 2 spirit: only real evidence moves salience).

        Returns False if the key doesn't exist (caller treats it like
        touch_attention's False path)."""
        now = _now_iso()
        with self._conn() as conn:
            cur = conn.execute(
                """
                UPDATE attention_items
                SET label=?, last_touched=?, status='active',
                    touch_source='judged_touch'
                WHERE key=?
                """,
                (new_label, now, key),
            )
            return cur.rowcount > 0

    def append_note(
        self,
        key: str,
        line: str,
        tag: Optional[str] = None,
        max_len: int = 2000,
    ) -> bool:
        """Append-only structured note update (Bug-2 guardrail, 2026-10-11).

        For incremental note lines from sessions/assessments. Unlike
        set_attention_note() this path can never silently replace or
        prepend a whole note:

          - APPENDS at the end (existing + ' | ' + entry). The existing
            note is always preserved.
          - Stamps ONE timestamp per line: '[YYYY-MM-DD HH:MM] ' (then an
            optional '[tag] ' identifying the writer). A line that already
            carries our timestamp stamp is stored as-is — never
            double-stamped (the '[13:00] [11:17] [11:17]' stacking bug).
          - REFUSES exact duplicates: if the same content line (ignoring
            its timestamp stamp) already exists in the note, nothing is
            written and False is returned.
          - Trims to max_len by dropping the OLDEST timestamped segments
            first; base (undated) note text and the newest line survive.

        Updates last_touched (a note write IS a state change) but does
        NOT boost salience or reactivate status. Returns False if the
        item doesn't exist, the line is empty, or the line is a duplicate.
        """
        if not (line or "").strip():
            return False
        now = _now_iso()
        with self._conn() as conn:
            row = conn.execute(
                "SELECT note FROM attention_items WHERE key=?", (key,)
            ).fetchone()
            if row is None:
                return False
            existing = row["note"] or ""
            body = line.strip()
            if _EXCERPT_PREFIX_RE.match(body):
                # Already carries our stamp — stamp-once guarantee.
                entry = f"{body} [{tag}]" if tag else body
            else:
                stamped = f"[{_note_stamp()}]"
                entry = f"{stamped} [{tag}] {body}" if tag else (
                    f"{stamped} {body}"
                )
            # Duplicate refusal: compare stamp-stripped content.
            new_content = _strip_note_stamp(entry).casefold()
            for segment in existing.split(" | "):
                if segment and _strip_note_stamp(
                    segment
                ).casefold() == new_content:
                    return False
            if existing:
                combined = f"{existing} | {entry}"
            else:
                combined = entry
            combined = _trim_note_to_len(combined, max_len)
            conn.execute(
                "UPDATE attention_items SET note=?, last_touched=? "
                "WHERE key=?",
                (combined, now, key),
            )
            return True

    def set_attention_status(self, key: str, status: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE attention_items SET status=? WHERE key=?",
                (status, key),
            )
            return cur.rowcount > 0

    def delete_attention(self, key: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM attention_items WHERE key=?", (key,))
            return cur.rowcount > 0

    # --- item briefs (S5 briefing stage) --------------------------------- #

    def upsert_brief(
        self,
        item_key: str,
        objective: str,
        scope: Optional[str] = None,
        done_when: Optional[str] = None,
        constraints: Optional[list] = None,
        source: str = "note_only",
    ) -> None:
        """Create or overwrite the item's structured brief (S5).

        source stamps provenance honestly: 'llm' when the briefing LLM
        derived it, 'note_only' when the derivation failed and the raw
        note is the brief (under-briefed — digest watch line).
        """
        now = _now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO item_briefs
                  (item_key, objective, scope, done_when, constraints,
                   source, created_at, updated_at)
                VALUES (?,?,?,?,?,?,?,?)
                ON CONFLICT(item_key) DO UPDATE SET
                  objective=excluded.objective,
                  scope=excluded.scope,
                  done_when=excluded.done_when,
                  constraints=excluded.constraints,
                  source=excluded.source,
                  updated_at=excluded.updated_at
                """,
                (
                    item_key, objective, scope, done_when,
                    _json_dumps(constraints or []), source, now, now,
                ),
            )

    def get_brief(self, item_key: str) -> Optional[ItemBrief]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM item_briefs WHERE item_key=?", (item_key,)
            ).fetchone()
            return self._row_to_brief(row) if row else None

    def get_briefs(self, item_keys: list) -> dict:
        """Batch fetch: {item_key: ItemBrief} for the keys that have one."""
        if not item_keys:
            return {}
        out: dict = {}
        with self._conn() as conn:
            for i in range(0, len(item_keys), 200):
                chunk = item_keys[i:i + 200]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT * FROM item_briefs WHERE item_key IN "
                    f"({placeholders})",
                    chunk,
                ).fetchall()
                for row in rows:
                    out[row["item_key"]] = self._row_to_brief(row)
        return out

    @staticmethod
    def _row_to_brief(row: sqlite3.Row) -> ItemBrief:
        return ItemBrief(
            item_key=row["item_key"],
            objective=row["objective"],
            scope=row["scope"],
            done_when=row["done_when"],
            constraints=_json_loads(row["constraints"]) or [],
            source=row["source"] if "source" in row.keys() else "note_only",
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    # --- plan phases (S6 planning stage) ---------------------------------- #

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
        """Create or overwrite the plan's phase (S6).

        source stamps provenance honestly: 'llm' when the planning LLM
        derived it, 'fallback' when the derivation failed and the
        plan's current_step is the only known approach (minimal — never
        fabricated specificity).

        Post-S7 cutover the phase keys to the ITEM: pass item_key (new
        derivations use the item key as plan_id too — the column name
        is a legacy alias; pre-cutover rows keep their old UUIDs with
        item_key populated by the migration).
        """
        now = _now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO plan_phases
                  (plan_id, item_key, methods, resources, dependencies,
                   commitments, source, derived_from_brief_updated_at,
                   created_at, updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(plan_id) DO UPDATE SET
                  item_key=COALESCE(excluded.item_key, plan_phases.item_key),
                  methods=excluded.methods,
                  resources=excluded.resources,
                  dependencies=excluded.dependencies,
                  commitments=excluded.commitments,
                  source=excluded.source,
                  derived_from_brief_updated_at=
                    excluded.derived_from_brief_updated_at,
                  updated_at=excluded.updated_at
                """,
                (
                    plan_id, item_key or plan_id,
                    _json_dumps(methods or []),
                    _json_dumps(resources or []),
                    _json_dumps(dependencies or []),
                    _json_dumps(commitments or []),
                    source, derived_from_brief_updated_at, now, now,
                ),
            )

    def get_plan_phase(self, plan_id: str) -> Optional[PlanPhase]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM plan_phases WHERE plan_id=?", (plan_id,)
            ).fetchone()
            return self._row_to_plan_phase(row) if row else None

    def get_plan_phase_for_item(self, item_key: str) -> Optional[PlanPhase]:
        """The item's plan phase (post-S7: phases key to items)."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM plan_phases WHERE item_key=?",
                (item_key,),
            ).fetchone()
            return self._row_to_plan_phase(row) if row else None

    def get_plan_phases(self, plan_ids: list) -> dict:
        """Batch fetch: {plan_id: PlanPhase} for the plans that have one."""
        if not plan_ids:
            return {}
        out: dict = {}
        with self._conn() as conn:
            for i in range(0, len(plan_ids), 200):
                chunk = plan_ids[i:i + 200]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT * FROM plan_phases WHERE plan_id IN "
                    f"({placeholders})",
                    chunk,
                ).fetchall()
                for row in rows:
                    out[row["plan_id"]] = self._row_to_plan_phase(row)
        return out

    def get_plan_phases_for_items(self, item_keys: list) -> dict:
        """Batch fetch by ITEM: {item_key: PlanPhase} (post-S7)."""
        if not item_keys:
            return {}
        out: dict = {}
        with self._conn() as conn:
            for i in range(0, len(item_keys), 200):
                chunk = item_keys[i:i + 200]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT * FROM plan_phases WHERE item_key IN "
                    f"({placeholders})",
                    chunk,
                ).fetchall()
                for row in rows:
                    out[row["item_key"]] = self._row_to_plan_phase(row)
        return out

    @staticmethod
    def _row_to_plan_phase(row: sqlite3.Row) -> PlanPhase:
        return PlanPhase(
            plan_id=row["plan_id"],
            methods=_json_loads(row["methods"]) or [],
            resources=_json_loads(row["resources"]) or [],
            dependencies=_json_loads(row["dependencies"]) or [],
            commitments=_json_loads(row["commitments"]) or [],
            source=row["source"] if "source" in row.keys() else "fallback",
            derived_from_brief_updated_at=(
                row["derived_from_brief_updated_at"]
                if "derived_from_brief_updated_at" in row.keys() else None
            ),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    # --- goals (S7 goal layer) ---------------------------------------------- #

    def upsert_goal(
        self,
        item_key: str,
        goal: str,
        success_check: Optional[str] = None,
        goal_source: str = "llm",
        derived_from_brief_updated_at: Optional[str] = None,
    ) -> None:
        """Create or overwrite the item's goal (S7 goal layer).

        goal_source keeps the S1 semantics: 'llm' = derived by the
        planner; 'template' = the circular fallback ("Understand and
        resolve X") — flagged, never auto-completes (S2), and moot
        after the old-infrastructure decommission.
        """
        now = _now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO goals
                  (item_key, goal, success_check, goal_source,
                   derived_from_brief_updated_at, created_at, updated_at)
                VALUES (?,?,?,?,?,?,?)
                ON CONFLICT(item_key) DO UPDATE SET
                  goal=excluded.goal,
                  success_check=excluded.success_check,
                  goal_source=excluded.goal_source,
                  derived_from_brief_updated_at=
                    excluded.derived_from_brief_updated_at,
                  updated_at=excluded.updated_at
                """,
                (
                    item_key, goal, success_check, goal_source,
                    derived_from_brief_updated_at, now, now,
                ),
            )

    def get_goal(self, item_key: str) -> Optional[Goal]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM goals WHERE item_key=?", (item_key,)
            ).fetchone()
            return self._row_to_goal(row) if row else None

    def get_goals(self, item_keys: list) -> dict:
        """Batch fetch: {item_key: Goal} for the keys that have one."""
        if not item_keys:
            return {}
        out: dict = {}
        with self._conn() as conn:
            for i in range(0, len(item_keys), 200):
                chunk = item_keys[i:i + 200]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT * FROM goals WHERE item_key IN "
                    f"({placeholders})",
                    chunk,
                ).fetchall()
                for row in rows:
                    out[row["item_key"]] = self._row_to_goal(row)
        return out

    @staticmethod
    def _row_to_goal(row: sqlite3.Row) -> Goal:
        return Goal(
            item_key=row["item_key"],
            goal=row["goal"],
            success_check=row["success_check"],
            goal_source=row["goal_source"]
            if "goal_source" in row.keys() else "llm",
            derived_from_brief_updated_at=(
                row["derived_from_brief_updated_at"]
                if "derived_from_brief_updated_at" in row.keys() else None
            ),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    # --- step phases (S7 step layer) ---------------------------------------- #

    def upsert_step_phase(
        self,
        plan_id: str,
        steps: Optional[list] = None,
        source: str = "fallback",
        derived_from_plan_phase_updated_at: Optional[str] = None,
        item_key: Optional[str] = None,
    ) -> None:
        """Create or overwrite the plan's step phase (S7).

        `steps` must already be ORDERED; positions are normalized to
        1..N in array order on write (the ordering IS this layer's
        job). source stamps provenance honestly: 'llm' when the
        step-phase LLM derived it, 'fallback' when derivation failed
        and the plan phase's first method is the sole known step.

        Post-S7 cutover: pass item_key (new derivations use the item
        key as plan_id too; pre-cutover rows keep their old UUIDs with
        item_key populated by the migration).
        """
        normalized = []
        for i, s in enumerate(steps or [], start=1):
            if not isinstance(s, dict):
                continue
            s = dict(s)
            s["position"] = i
            # progress lives HERE — every step carries a state; derived
            # steps start pending (a derivation observed nothing)
            if s.get("state") not in ("pending", "in_progress", "done",
                                      "blocked"):
                s["state"] = "pending"
            normalized.append(s)
        now = _now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO step_phases
                  (plan_id, item_key, steps, source,
                   derived_from_plan_phase_updated_at, created_at, updated_at)
                VALUES (?,?,?,?,?,?,?)
                ON CONFLICT(plan_id) DO UPDATE SET
                  item_key=COALESCE(excluded.item_key, step_phases.item_key),
                  steps=excluded.steps,
                  source=excluded.source,
                  derived_from_plan_phase_updated_at=
                    excluded.derived_from_plan_phase_updated_at,
                  updated_at=excluded.updated_at
                """,
                (
                    plan_id, item_key or plan_id,
                    _json_dumps(normalized), source,
                    derived_from_plan_phase_updated_at, now, now,
                ),
            )

    def get_step_phase(self, plan_id: str) -> Optional[StepPhase]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM step_phases WHERE plan_id=?", (plan_id,)
            ).fetchone()
            return self._row_to_step_phase(row) if row else None

    def get_step_phases(self, plan_ids: list) -> dict:
        """Batch fetch: {plan_id: StepPhase} for the plans that have one."""
        if not plan_ids:
            return {}
        out: dict = {}
        with self._conn() as conn:
            for i in range(0, len(plan_ids), 200):
                chunk = plan_ids[i:i + 200]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT * FROM step_phases WHERE plan_id IN "
                    f"({placeholders})",
                    chunk,
                ).fetchall()
                for row in rows:
                    out[row["plan_id"]] = self._row_to_step_phase(row)
        return out

    def get_step_phase_for_item(self, item_key: str) -> Optional[StepPhase]:
        """The item's step phase (post-S7: phases key to items)."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM step_phases WHERE item_key=?",
                (item_key,),
            ).fetchone()
            return self._row_to_step_phase(row) if row else None

    def get_step_phases_for_items(self, item_keys: list) -> dict:
        """Batch fetch by ITEM: {item_key: StepPhase} (post-S7)."""
        if not item_keys:
            return {}
        out: dict = {}
        with self._conn() as conn:
            for i in range(0, len(item_keys), 200):
                chunk = item_keys[i:i + 200]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT * FROM step_phases WHERE item_key IN "
                    f"({placeholders})",
                    chunk,
                ).fetchall()
                for row in rows:
                    out[row["item_key"]] = self._row_to_step_phase(row)
        return out

    def update_step_state_for_item(
        self,
        item_key: str,
        position: int,
        state: str,
        done_evidence: Optional[str] = None,
    ) -> Optional[StepPhase]:
        """Transition one step's state by ITEM key (post-S7)."""
        phase = self.get_step_phase_for_item(item_key)
        if phase is None:
            return None
        return self.update_step_state(
            phase.plan_id, position, state, done_evidence=done_evidence)

    def update_step_state(
        self,
        plan_id: str,
        position: int,
        state: str,
        done_evidence: Optional[str] = None,
    ) -> Optional[StepPhase]:
        """Transition one step's state (S7 progress lives HERE, not in
        a rewritten pointer). Moving to 'done' stamps done_evidence
        (what observed fact closed it) and done_at (loop-guard
        progression input). Returns the updated phase, or None when
        the phase/position doesn't exist or the state is unknown.

        S8 hardening (spec §3): the transition matrix is enforced —
        `done` is TERMINAL (a done step can never leave done; a done→done
        re-write is an idempotent no-op that preserves the ORIGINAL
        done_at), and moving to done REQUIRES non-empty done_evidence
        (the observed fact) unless the step already carries one.
        Violations raise IllegalStepTransition — no silent corruption.
        """
        if state not in ("pending", "in_progress", "done", "blocked"):
            return None
        phase = self.get_step_phase(plan_id)
        if phase is None:
            return None
        steps = [dict(s) for s in phase.steps if isinstance(s, dict)]
        target = next(
            (s for s in steps if s.get("position") == position), None)
        if target is None:
            return None
        current = target.get("state") or "pending"
        if state == current:
            # Idempotence: same-state writes are no-ops — done→done must
            # NOT re-stamp done_at (the original stamp IS the
            # progression fact the loop guard reads).
            return self.get_step_phase(plan_id)
        legal = _STEP_TRANSITIONS.get(current)
        if legal is None:
            raise IllegalStepTransition(
                f"step {plan_id}#{position}: unknown current state "
                f"{current!r}")
        if state not in legal:
            raise IllegalStepTransition(
                f"step {plan_id}#{position}: illegal transition "
                f"{current!r} → {state!r} (done is terminal)")
        if state == "done" and not (done_evidence or "").strip():
            # The derivation-time done_evidence is the TARGET description
            # ("the observed fact your action must produce"), not proof.
            # Completion requires fresh evidence from the caller.
            raise IllegalStepTransition(
                f"step {plan_id}#{position}: cannot move to 'done' "
                f"without done_evidence (the observed fact)")
        target["state"] = state
        if state == "done":
            if done_evidence is not None:
                target["done_evidence"] = done_evidence
            target["done_at"] = _now_iso()
        else:
            target.pop("done_at", None)
            if done_evidence is not None:
                target["done_evidence"] = done_evidence
        now = _now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE step_phases
                   SET steps=?, updated_at=?
                 WHERE plan_id=?
                """,
                (_json_dumps(steps), now, plan_id),
            )
        return self.get_step_phase(plan_id)

    @staticmethod
    def _row_to_step_phase(row: sqlite3.Row) -> StepPhase:
        return StepPhase(
            plan_id=row["plan_id"],
            steps=_json_loads(row["steps"]) or [],
            source=row["source"] if "source" in row.keys() else "fallback",
            derived_from_plan_phase_updated_at=(
                row["derived_from_plan_phase_updated_at"]
                if "derived_from_plan_phase_updated_at" in row.keys()
                else None
            ),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _row_to_attention(self, row: sqlite3.Row) -> AttentionItem:
        age = _now_ts() - _parse_iso(row["last_touched"]).timestamp()
        import math

        tau = max(row["decay_tau"], 1)
        salience = row["salience_base"] * math.exp(-age / tau)
        salience = max(0.0, min(1.0, salience))
        # auto-tag fading when salience drops below threshold
        status = row["status"]
        if status == "active" and salience < 0.25:
            status = "fading"
        return AttentionItem(
            key=row["key"],
            label=row["label"],
            kind=row["kind"],
            salience=salience,
            status=status,
            note=row["note"],
            source_refs=_json_loads(row["source_refs"]) or [],
            last_touched=row["last_touched"],
            created_at=row["created_at"],
            decay_tau=row["decay_tau"],
            metadata=_json_loads(row["metadata"]) or {},
            owner=row["owner"] if "owner" in row.keys() else "peaches",
            touch_source=(
                row["touch_source"]
                if "touch_source" in row.keys()
                else None
            ),
        )

    def get_attention(self, key: str) -> Optional[AttentionItem]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM attention_items WHERE key=?", (key,)
            ).fetchone()
            return self._row_to_attention(row) if row else None

    def list_attention(
        self, include_resolved: bool = False, kind: Optional[str] = None
    ) -> list[AttentionItem]:
        with self._conn() as conn:
            q = "SELECT * FROM attention_items"
            clauses, params = [], []
            if not include_resolved:
                clauses.append("status != 'resolved'")
            if kind:
                clauses.append("kind=?")
                params.append(kind)
            if clauses:
                q += " WHERE " + " AND ".join(clauses)
            q += " ORDER BY last_touched DESC"
            rows = conn.execute(q, params).fetchall()
            items = [self._row_to_attention(r) for r in rows]
            # sort by live salience desc so decayed items sink naturally
            items.sort(key=lambda a: a.salience, reverse=True)
            return items

    def decay_pass(self) -> dict:
        """Walk all attention items, materialize decayed salience, demote
        over-age actives to 'fading', and return a summary. Idempotent
        and cheap.

        Finding #1 (2026-11-24): decay NEVER auto-resolves. The old
        <0.05 branch flipped items to 'resolved' with no closure note,
        no event, no log — 149 of 162 resolved items carried no story,
        and the 11/09 mass-resolution of 7 live lanes matched this
        writer's signature. Over-age items now transition to 'fading'
        (still visible, still in the working set); resolution stays a
        deliberate act (the resolve verb's resolve_with_log, or the
        repair script) and must carry a closure note + event."""
        items = self.list_attention(include_resolved=True)
        summary = {"total": len(items), "fading": 0, "resolved": 0, "touched": 0}
        for it in items:
            if it.status == "resolved":
                summary["resolved"] += 1  # census only — never written here
                continue
            if it.salience < 0.25 and it.status == "active":
                self.set_attention_status(it.key, "fading")
                summary["fading"] += 1
            summary["touched"] += 1
        return summary

    def enforce_active_cap(self, max_active_items: int) -> list[str]:
        """Cap the ACTIVE attention set at `max_active_items` (2026-09-16
        salience de-saturation, Fix 3): when more than that many items
        hold status='active', demote the lowest-live-salience actives to
        status='fading' until the active count is within the cap.

        ('Fading' items stay in the working set but out of the active
        set — demotion cannot shrink a count that includes fading, so
        the cap targets the active set; a deliberate touch_attention()
        reactivates a demoted item.) Never resolves or deletes anything.
        Ranking uses live salience (base * exp(-age/tau)), so stale
        low-salience actives demote first. Returns the demoted keys in
        demotion order.
        """
        import math

        now_ts = _now_ts()
        demoted: list[str] = []
        with self._conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM attention_items "
                "WHERE status='active'"
            ).fetchone()
            excess = row["n"] - max_active_items
            if excess <= 0:
                return demoted

            candidates = conn.execute(
                "SELECT key, salience_base, last_touched, decay_tau "
                "FROM attention_items WHERE status='active'"
            ).fetchall()

            def _live_salience(r: sqlite3.Row) -> float:
                try:
                    age = max(0.0, now_ts - _parse_iso(r["last_touched"]).timestamp())
                except (ValueError, TypeError):
                    age = 0.0
                tau = max(r["decay_tau"], 1)
                return max(0.0, min(1.0, r["salience_base"] * math.exp(-age / tau)))

            for r in sorted(candidates, key=_live_salience):
                if excess <= 0:
                    break
                conn.execute(
                    "UPDATE attention_items SET status='fading' WHERE key=?",
                    (r["key"],),
                )
                demoted.append(r["key"])
                excess -= 1
        return demoted

    # --- emotional context ---------------------------------------------- #

    def set_emotional_context(
        self,
        scope: str,
        energy: float,
        valence: float,
        intensity: float,
        note: Optional[str] = None,
    ) -> None:
        energy = max(0.0, min(1.0, energy))
        valence = max(-1.0, min(1.0, valence))
        intensity = max(0.0, min(1.0, intensity))
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO emotional_context
                  (scope, energy, valence, intensity, note, updated_at)
                VALUES (?,?,?,?,?,?)
                ON CONFLICT(scope) DO UPDATE SET
                  energy=excluded.energy, valence=excluded.valence,
                  intensity=excluded.intensity, note=excluded.note,
                  updated_at=excluded.updated_at
                """,
                (scope, energy, valence, intensity, note, _now_iso()),
            )

    def get_emotional_context(self, scope: str) -> Optional[EmotionalContext]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM emotional_context WHERE scope=?", (scope,)
            ).fetchone()
            if not row:
                return None
            return EmotionalContext(
                scope=row["scope"],
                energy=row["energy"],
                valence=row["valence"],
                intensity=row["intensity"],
                note=row["note"],
                updated_at=row["updated_at"],
            )

    def all_emotional_context(self) -> list[EmotionalContext]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM emotional_context ORDER BY scope"
            ).fetchall()
            return [
                EmotionalContext(
                    scope=r["scope"],
                    energy=r["energy"],
                    valence=r["valence"],
                    intensity=r["intensity"],
                    note=r["note"],
                    updated_at=r["updated_at"],
                )
                for r in rows
            ]

    # --- texture samples ------------------------------------------------- #

    def add_texture_sample(
        self,
        scope: str,
        energy: float,
        valence: float,
        intensity: float,
        note: Optional[str] = None,
        taken_at: Optional[str] = None,
    ) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO texture_samples
                  (scope, energy, valence, intensity, note, taken_at)
                VALUES (?,?,?,?,?,?)
                """,
                (scope, energy, valence, intensity, note, taken_at or _now_iso()),
            )
            return cur.lastrowid

    def get_texture_profile(self, scope: str, limit: int = 168) -> list[TextureSample]:
        """Rolling window of samples (default 168 = 7 days @ 1/hr)."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM texture_samples WHERE scope=? "
                "ORDER BY taken_at DESC LIMIT ?",
                (scope, limit),
            ).fetchall()
            out = [
                TextureSample(
                    scope=r["scope"],
                    energy=r["energy"],
                    valence=r["valence"],
                    intensity=r["intensity"],
                    note=r["note"],
                    taken_at=r["taken_at"],
                )
                for r in rows
            ]
            out.reverse()  # chronological for plotting
            return out

    # --- events (Pillar 1 ingress) -------------------------------------- #

    def record_event(
        self, source: str, kind: str, payload: Optional[dict] = None
    ) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO events (source, kind, payload, surfaced, created_at)
                VALUES (?,?,?,?,?)
                """,
                (source, kind, _json_dumps(payload), 0, _now_iso()),
            )
            return cur.lastrowid

    def get_unsurfaced_events(self, limit: int = 50) -> list[Event]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM events WHERE surfaced=0 "
                "ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [
                Event(
                    id=r["id"],
                    source=r["source"],
                    kind=r["kind"],
                    payload=_json_loads(r["payload"]) or {},
                    surfaced=False,
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    def mark_surfaced(self, event_id: int) -> bool:
        with self._conn() as conn:
            cur = conn.execute("UPDATE events SET surfaced=1 WHERE id=?", (event_id,))
            return cur.rowcount > 0

    def recent_events(self, limit: int = 50) -> list[Event]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM events ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [
                Event(
                    id=r["id"],
                    source=r["source"],
                    kind=r["kind"],
                    payload=_json_loads(r["payload"]) or {},
                    surfaced=bool(r["surfaced"]),
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    def last_interaction_event_ts(self) -> Optional[str]:
        """Return created_at of the most recent interaction-flavored event,
        or None. Covers source='interaction' (refresh_on_interaction and
        friends) and source='conversation' (post_conversation_update,
        kind='interaction_<type>').

        Targeted query on purpose: recent_events(limit=50) is buried under
        session_modified noise in busy periods, which is exactly how real
        interaction events stop registering.
        """
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT created_at FROM events
                WHERE source IN ('interaction', 'conversation')
                   OR kind LIKE 'interaction%'
                ORDER BY created_at DESC
                LIMIT 1
                """
            ).fetchone()
            return row["created_at"] if row else None

    # --- threads (Pillar 7) --------------------------------------------- #

    def upsert_thread(
        self,
        thread_id: str,
        title: str,
        scope: str,
        metadata: Optional[dict] = None,
    ) -> None:
        now = _now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO threads (thread_id, title, scope, last_active, metadata)
                VALUES (?,?,?,?,?)
                ON CONFLICT(thread_id) DO UPDATE SET
                  title=excluded.title, scope=excluded.scope,
                  metadata=COALESCE(excluded.metadata, threads.metadata),
                  last_active=excluded.last_active
                """,
                (thread_id, title, scope, now, _json_dumps(metadata)),
            )

    def touch_thread(self, thread_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE threads SET last_active=? WHERE thread_id=?",
                (_now_iso(), thread_id),
            )
            return cur.rowcount > 0

    def get_threads(self, scope: Optional[str] = None) -> list[Thread]:
        with self._conn() as conn:
            if scope:
                rows = conn.execute(
                    "SELECT * FROM threads WHERE scope=? ORDER BY last_active DESC",
                    (scope,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM threads ORDER BY last_active DESC"
                ).fetchall()
            return [
                Thread(
                    thread_id=r["thread_id"],
                    title=r["title"],
                    scope=r["scope"],
                    last_active=r["last_active"],
                    metadata=_json_loads(r["metadata"]) or {},
                )
                for r in rows
            ]

    def link_threads(
        self,
        from_id: str,
        to_id: str,
        relation: str,
        note: Optional[str] = None,
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO thread_links (from_id, to_id, relation, note, created_at)
                VALUES (?,?,?,?,?)
                ON CONFLICT(from_id, to_id, relation) DO UPDATE SET note=excluded.note
                """,
                (from_id, to_id, relation, note, _now_iso()),
            )

    def get_thread_links(self, thread_id: str) -> list[ThreadLink]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM thread_links WHERE from_id=? OR to_id=? "
                "ORDER BY created_at DESC",
                (thread_id, thread_id),
            ).fetchall()
            return [
                ThreadLink(
                    from_id=r["from_id"],
                    to_id=r["to_id"],
                    relation=r["relation"],
                    note=r["note"],
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    # --- intake candidates (Pillar 2 — limbic staging queue) ---------- #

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
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO intake_candidates
                  (source_file, session_id, matched_keys, excerpt,
                   activity_score, signals, status, processed_at,
                   promoted_to, created_at, enrichment_status, enrichment_error,
                   limbic_pertinency_score, limbic_pertinency_reasoning,
                   speaker_role)
                VALUES (?,?,?,?,?,?, 'pending', NULL, NULL, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_file,
                    session_id,
                    _json_dumps(matched_keys),
                    excerpt,
                    float(activity_score),
                    _json_dumps(signals),
                    _now_iso(),
                    enrichment_status,
                    enrichment_error,
                    float(pertinency_score),
                    pertinency_reasoning,
                    speaker_role,
                ),
            )
            return cur.lastrowid

    def get_pending_candidates(self, limit: int = 20,
                               oldest_first: bool = False) -> list[IntakeCandidate]:
        with self._conn() as conn:
            order = ("created_at, id" if oldest_first
                     else "activity_score DESC, created_at DESC")
            rows = conn.execute(
                f"SELECT * FROM intake_candidates WHERE status='pending' "
                f"ORDER BY {order} LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_candidate(r) for r in rows]

    def get_reviewed_candidates(self, limit: int = 50) -> list[IntakeCandidate]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM intake_candidates WHERE status='reviewed' "
                "ORDER BY processed_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_candidate(r) for r in rows]

    def get_queued_candidates(self, limit: int | None = None) -> list[IntakeCandidate]:
        """Candidates parked by the new-item gate (status='queued',
        v1.1): the active board was full, so the group waits here —
        visible for re-evaluation when the board has room, never
        dropped. limit is None by default (Michael GO 11/30 20:02:
        "no need for a limit on that part of the house at all" — the
        200-row cap bounded the re-entry bite, but the 11/30 backlog
        drain showed the gate can chew thousands in minutes when the
        wiring is right); pass an int to bound it deliberately."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM intake_candidates WHERE status='queued' "
                "ORDER BY activity_score DESC, created_at DESC"
                + (" LIMIT ?" if limit is not None else ""),
                (limit,) if limit is not None else (),
            ).fetchall()
            return [self._row_to_candidate(r) for r in rows]

    def get_recent_candidates_for_item(
        self, item_key: str, hours: float = 4.0,
    ) -> list[IntakeCandidate]:
        """Return candidates created in the last `hours` hours whose
        matched_keys include item_key. Used by the assessor to see fresh
        stimulus even before the note field is updated."""
        cutoff = _now_iso()
        from datetime import datetime, timedelta, timezone
        cutoff_dt = datetime.now(timezone.utc) - timedelta(hours=hours)
        cutoff = cutoff_dt.strftime("%Y-%m-%dT%H:%M:%S")
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM intake_candidates WHERE created_at >= ? "
                "ORDER BY created_at DESC LIMIT 200",
                (cutoff,),
            ).fetchall()
            candidates = [self._row_to_candidate(r) for r in rows]
        # Filter by item_key in Python (matched_keys is JSON).
        # Verified-first (2026-10-19 rewire): rows the GLM verifier has judged
        # match ONLY on its verified keys — raw regex/Kai keys on those rows
        # are candidates, not verdicts, and must not drive salience stimulus.
        # Rows without a verifier overlay still fall back to raw matched_keys.
        matched = []
        for c in candidates:
            if c.assoc_verified_json:
                try:
                    v = json.loads(c.assoc_verified_json)
                    verified_keys = set(v.get("verified") or [])
                except (ValueError, TypeError):
                    verified_keys = None
                if verified_keys is not None:
                    if item_key in verified_keys:
                        matched.append(c)
                    continue
            if item_key in (c.matched_keys or []):
                matched.append(c)
        return matched

    def get_candidate(self, candidate_id: int) -> Optional[IntakeCandidate]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM intake_candidates WHERE id=?", (candidate_id,)
            ).fetchone()
            return self._row_to_candidate(row) if row else None

    # --- capacitor quarantine (Intake Capacitor v1, 2026-11-29) ------- #

    def quarantine_candidate(
        self,
        session_id: Optional[str],
        speaker_role: Optional[str],
        excerpt: str,
        rule_id: str,
        rules_version: int,
    ) -> int:
        """Record a deterministically-dropped toolResult row. Every drop
        carries a rule ID — no silent drops, ever. Returns the row id."""
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO capacitor_quarantine
                  (session_id, speaker_role, excerpt, rule_id, rules_version)
                VALUES (?,?,?,?,?)
                """,
                (session_id, speaker_role, excerpt, rule_id, int(rules_version)),
            )
            return cur.lastrowid

    def get_quarantined(
        self, limit: int = 100, rule_id: Optional[str] = None,
    ) -> list[dict]:
        """Read quarantined rows, newest first. Optional rule_id filter."""
        with self._conn() as conn:
            if rule_id:
                rows = conn.execute(
                    "SELECT * FROM capacitor_quarantine WHERE rule_id=? "
                    "ORDER BY created_at DESC, id DESC LIMIT ?",
                    (rule_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM capacitor_quarantine "
                    "ORDER BY created_at DESC, id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def quarantine_count(self, rule_id: Optional[str] = None) -> int:
        with self._conn() as conn:
            if rule_id:
                row = conn.execute(
                    "SELECT COUNT(*) FROM capacitor_quarantine WHERE rule_id=?",
                    (rule_id,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) FROM capacitor_quarantine"
                ).fetchone()
            return int(row[0])

    def purge_quarantine(self, older_than_days: int = 28) -> int:
        """Delete quarantined rows older than the retention window.
        Returns rows deleted. Caller decides when to run this — the
        capacitor is in-process and deliberately NOT cron-wired."""
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM capacitor_quarantine "
                f"WHERE created_at < datetime('now', '-{int(older_than_days)} days')"
            )
            return cur.rowcount

    # ------------------------------------------------------------------ #
    # Canonical state (Fix 2) — single-source-of-truth read/check paths
    # ------------------------------------------------------------------ #

    def get_item_state_summary(
        self, key: str, stimulus_hours: float = 24.0,
    ) -> Optional[dict]:
        """Assemble the canonical current state of one attention item from
        its projections. This is THE read path for 'what is the state of
        this item' — all readers should converge here (Fix 2 phase 1).

        Reads:
          - attention_items row (label, kind, status, salience, note, owner)
          - active plans attached to the item (goal / current_step /
            watching_for)
          - most recent intake candidate excerpt matched to the item
          - most recent action assessment (proposed_action) — defensive
            raw read; the table may not exist in non-AAEL DBs

        Returns None if the item doesn't exist.
        """
        item = self.get_attention(key)
        if item is None:
            return None

        age_days = item.age_seconds() / 86400.0

        plans = []
        try:
            for plan in self.get_plans_for_item(key):
                if plan.status != "active":
                    continue
                plans.append({
                    "plan_id": plan.plan_id,
                    "goal": plan.goal,
                    "current_step": plan.current_step,
                    "watching_for": plan.watching_for,
                })
        except Exception:
            pass  # plans table may be absent in minimal DBs

        latest_stimulus = None
        try:
            cands = self.get_recent_candidates_for_item(
                key, hours=stimulus_hours,
            )
            if cands:
                latest_stimulus = {
                    "excerpt": (cands[0].excerpt or "")[:200],
                    "created_at": cands[0].created_at,
                    "enrichment_status": cands[0].enrichment_status,
                }
        except Exception:
            pass

        latest_assessment = None
        try:
            with self._conn() as conn:
                row = conn.execute(
                    "SELECT proposed_action, status, created_at "
                    "FROM action_assessments WHERE item_key=? "
                    "ORDER BY created_at DESC LIMIT 1",
                    (key,),
                ).fetchone()
            if row:
                latest_assessment = {
                    "proposed_action": row["proposed_action"],
                    "status": row["status"],
                    "created_at": row["created_at"],
                }
        except Exception:
            pass  # action_assessments table may be absent

        return {
            "key": item.key,
            "label": item.label,
            "kind": item.kind,
            "status": item.status,
            "salience": item.salience,
            "age_days": age_days,
            "note": item.note,
            "last_touched": item.last_touched,
            "owner": item.owner,
            "plans": plans,
            "latest_stimulus": latest_stimulus,
            "latest_assessment": latest_assessment,
        }

    def verify_projections(self, key: str) -> dict:
        """Cross-projection consistency report for one attention item.

        Checks (Fix 2): the item's note, latest stimulus, active plan,
        and resolution events tell a coherent story. Returns a report
        dict — never raises. Used by tests and the heartbeat.

        Report shape:
          {
            "key": str,
            "exists": bool,
            "ok": bool,                  # True when no 'error' findings
            "findings": [ {level, projection, detail}, ... ]
          }
        """
        findings: list[dict] = []
        item = self.get_attention(key)
        if item is None:
            return {"key": key, "exists": False, "ok": False,
                    "findings": [{"level": "error", "projection": "attention_items",
                                   "detail": "item not found"}]}

        # --- note projection --- #
        if item.status == "active" and not (item.note or "").strip():
            findings.append({
                "level": "warning", "projection": "attention_items",
                "detail": "active item has an empty note",
            })
        if len(item.note or "") >= 500:
            findings.append({
                "level": "info", "projection": "attention_items",
                "detail": "note at max length — oldest entries falling off",
            })

        # --- stimulus projection (intake_candidates) --- #
        try:
            cands = self.get_recent_candidates_for_item(key, hours=24.0)
        except Exception:
            cands = []
        if cands and item.status == "active":
            latest = cands[0]
            # If the latest high-pertinency stimulus is neither reflected
            # in the note nor newer than the last note write, flag it.
            if latest.enrichment_status == "enriched" and \
               latest.limbic_pertinency_score >= 0.5:
                excerpt_prefix = (latest.excerpt or "")[:60]
                if excerpt_prefix and excerpt_prefix not in (item.note or ""):
                    findings.append({
                        "level": "warning", "projection": "intake_candidates",
                        "detail": (
                            "high-pertinency stimulus not reflected in note "
                            f"(candidate {latest.id})"
                        ),
                    })

        # --- plan projection --- #
        try:
            active_plans = [p for p in self.get_plans_for_item(key)
                            if p.status == "active"]
        except Exception:
            active_plans = []
        for p in active_plans:
            if not (p.current_step or "").strip():
                findings.append({
                    "level": "warning", "projection": "plans",
                    "detail": f"plan {p.plan_id} has empty current_step",
                })

        # --- resolution events projection --- #
        if item.status == "resolved":
            try:
                with self._conn() as conn:
                    row = conn.execute(
                        "SELECT id FROM events WHERE kind='attention_resolved' "
                        "AND payload LIKE ? LIMIT 1",
                        (f'%"{key}"%',),
                    ).fetchone()
                if row is None:
                    findings.append({
                        "level": "warning", "projection": "events",
                        "detail": "resolved item has no attention_resolved event",
                    })
            except Exception:
                pass

        errors = [f for f in findings if f["level"] == "error"]
        return {
            "key": key,
            "exists": True,
            "ok": len(errors) == 0,
            "findings": findings,
        }

    def set_candidate_status(
        self,
        candidate_id: int,
        status: str,
        promoted_to: Optional[str] = None,
    ) -> bool:
        with self._conn() as conn:
            cur = conn.execute(
                """
                UPDATE intake_candidates
                SET status=?, processed_at=?, promoted_to=?
                WHERE id=?
                """,
                (status, _now_iso(), promoted_to, candidate_id),
            )
            return cur.rowcount > 0

    def update_candidate_verdict(
        self,
        candidate_id: int,
        cortical_verdict: Optional[str] = None,
        cortical_reasoning: Optional[str] = None,
        alignment: Optional[str] = None,
    ) -> bool:
        """Update the cortical verdict fields on a candidate."""
        sets = []
        params = []
        for col, val in [("cortical_verdict", cortical_verdict),
                         ("cortical_reasoning", cortical_reasoning),
                         ("alignment", alignment)]:
            if val is not None:
                sets.append(f"{col}=?")
                params.append(val)
        if not sets:
            return False
        params.append(candidate_id)
        with self._conn() as conn:
            cur = conn.execute(
                f"UPDATE intake_candidates SET {', '.join(sets)} WHERE id=?",
                params,
            )
            return cur.rowcount > 0

    def _row_to_candidate(self, row: sqlite3.Row) -> IntakeCandidate:
        keys = row.keys()
        return IntakeCandidate(
            id=row["id"],
            source_file=row["source_file"],
            session_id=row["session_id"],
            matched_keys=_json_loads(row["matched_keys"]) or [],
            excerpt=row["excerpt"] or "",
            activity_score=row["activity_score"],
            signals=_json_loads(row["signals"]) or [],
            status=row["status"],
            processed_at=row["processed_at"],
            promoted_to=row["promoted_to"],
            created_at=row["created_at"],
            enrichment_status=row["enrichment_status"] or "regex_only",
            enrichment_error=row["enrichment_error"],
            speaker_role=(
                row["speaker_role"]
                if "speaker_role" in keys else None
            ),
            assoc_verified_json=(
                row["assoc_verified_json"]
                if "assoc_verified_json" in keys else None
            ),
            limbic_pertinency_score=(
                row["limbic_pertinency_score"]
                if "limbic_pertinency_score" in keys else 0.0
            ),
            limbic_pertinency_reasoning=(
                row["limbic_pertinency_reasoning"]
                if "limbic_pertinency_reasoning" in keys else None
            ),
            cortical_verdict=(
                row["cortical_verdict"]
                if "cortical_verdict" in keys else None
            ),
            cortical_reasoning=(
                row["cortical_reasoning"]
                if "cortical_reasoning" in keys else None
            ),
            alignment=(
                row["alignment"]
                if "alignment" in keys else None
            ),
        )

    # --- candidate ↔ event linkage (join table) ------------------------ #

    def link_candidate_events(
        self,
        candidate_id: int,
        source_file: str,
    ) -> int:
        """Link a newly created candidate to recent unsurfaced events from
        the same source file. Returns the number of links created.

        Match strategy (by basename of source_file):
          - email source: events with payload.$.file == basename
          - file source:  events with payload.$.path LIKE '%<basename>'
        Time window: last 120 minutes (generous to cover watcher restarts).
        Idempotent: the PK (candidate_id, event_id) prevents duplicate links.
        """
        basename = Path(source_file).name
        if not basename:
            return 0

        now_iso = _now_iso()
        links_created = 0

        with self._conn() as conn:
            # Email-source events: payload.file holds the basename.
            email_rows = conn.execute(
                """
                SELECT id FROM events
                WHERE source='email'
                  AND json_extract(payload, '$.file') = ?
                  AND surfaced=0
                  AND created_at > datetime('now', '-120 minutes')
                """,
                (basename,),
            ).fetchall()

            # File-source events: payload.path ends with the basename.
            file_rows = conn.execute(
                """
                SELECT id FROM events
                WHERE source='file'
                  AND json_extract(payload, '$.path') LIKE ?
                  AND surfaced=0
                  AND created_at > datetime('now', '-120 minutes')
                """,
                (f"%{basename}",),
            ).fetchall()

            matched_event_ids = {r["id"] for r in email_rows} | {
                r["id"] for r in file_rows
            }

            for event_id in matched_event_ids:
                try:
                    conn.execute(
                        """
                        INSERT INTO candidate_events
                            (candidate_id, event_id, match_reason, created_at)
                        VALUES (?, ?, 'same_source_file', ?)
                        """,
                        (candidate_id, event_id, now_iso),
                    )
                    links_created += 1
                except sqlite3.IntegrityError:
                    # PK conflict — link already exists. Skip.
                    pass

        return links_created

    def get_candidate_events(self, candidate_id: int) -> list[dict]:
        """Return event rows linked to a candidate, joined with event details.
        Each row: {event_id, source, kind, payload, surfaced, created_at,
                   match_reason, link_created_at}."""
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT e.id AS event_id, e.source, e.kind, e.payload,
                       e.surfaced, e.created_at AS event_created_at,
                       ce.match_reason, ce.created_at AS link_created_at
                FROM candidate_events ce
                JOIN events e ON ce.event_id = e.id
                WHERE ce.candidate_id = ?
                ORDER BY e.created_at DESC
                """,
                (candidate_id,),
            ).fetchall()
            return [
                {
                    "event_id": r["event_id"],
                    "source": r["source"],
                    "kind": r["kind"],
                    "payload": _json_loads(r["payload"]) or {},
                    "surfaced": bool(r["surfaced"]),
                    "event_created_at": r["event_created_at"],
                    "match_reason": r["match_reason"],
                    "link_created_at": r["link_created_at"],
                }
                for r in rows
            ]

    # --- touch de-flood ledger (build §3 / retro F1) -------------------- #

    def get_candidate_item_touch(
        self, item_key: str, source_key: str
    ) -> Optional[str]:
        """Return the pair's last touch timestamp, or None."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT last_touched FROM candidate_item_touches "
                "WHERE item_key=? AND source_key=?",
                (item_key, source_key),
            ).fetchone()
            return row["last_touched"] if row else None

    def set_candidate_item_touch(
        self, item_key: str, source_key: str, touched_at: Optional[str] = None
    ) -> None:
        """Record (or refresh) the pair's last touch timestamp."""
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO candidate_item_touches
                    (item_key, source_key, last_touched)
                VALUES (?,?,?)
                ON CONFLICT(item_key, source_key)
                DO UPDATE SET last_touched=excluded.last_touched
                """,
                (item_key, source_key, touched_at or _now_iso()),
            )

    def has_candidate_since(self, source_key: str, after_iso: str) -> bool:
        """True when a candidate from the given source (matched by source
        file basename, mirroring link_candidate_events) exists with
        created_at strictly after `after_iso` — i.e. a NEW candidate
        event since the pair's last touch."""
        if not source_key:
            return False
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM intake_candidates
                WHERE source_file LIKE '%' || ?
                  AND created_at > ?
                LIMIT 1
                """,
                (source_key, after_iso),
            ).fetchone()
            return row is not None

    def get_last_item_machinery_touch(
        self, item_key: str
    ) -> Optional[str]:
        """Most recent machinery touch for the item across ALL source
        pairs (MAX over the pair ledger) — the per-item clock for the
        §2.3 dedupe cap: per item per review cycle, ONE machinery write
        max regardless of how many source streams are firing."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT MAX(last_touched) AS t FROM candidate_item_touches "
                "WHERE item_key=?",
                (item_key,),
            ).fetchone()
            return row["t"] if row and row["t"] else None

    # --- snapshot renderer (bridges live state -> file layer) ---------- #

    def snapshot_markdown(self) -> str:
        meta = self.all_meta()
        items = self.list_attention(include_resolved=False)
        emo = self.all_emotional_context()
        unsurfaced = self.get_unsurfaced_events(limit=10)
        threads = self.get_threads()

        lines: list[str] = []
        lines.append("# Anima Report")
        lines.append("")
        lines.append(
            "_Live state snapshot rendered from the presence store. "
            "Complements (does not replace) the V1 Operating Brief._"
        )
        lines.append("")
        lines.append(f"_Rendered: {_now_iso()}_")

        # Degraded flag — if the most recent review cycle had problems,
        # surface them at the top of the snapshot.
        try:
            with self._conn() as conn:
                row = conn.execute(
                    "SELECT degraded_reasons FROM review_cycles "
                    "ORDER BY started_at DESC LIMIT 1"
                ).fetchone()
            if row and row["degraded_reasons"]:
                import json as _json
                parsed = _json.loads(row["degraded_reasons"])
                if isinstance(parsed, list) and parsed:
                    lines.append(
                        f"⚠️ DEGRADED: {', '.join(str(r) for r in parsed)}"
                    )
        except Exception:
            pass  # table missing or parse error — silently skip

        if meta:
            lines.append("")
            lines.append("## State")
            for k, v in meta.items():
                lines.append(f"- **{k}:** {v}")
        lines.append("")
        lines.append("## Currently Attending To")
        if not items:
            lines.append("_nothing active_")
        for it in items:
            bar = _salience_bar(it.salience)
            tag = f" [{it.kind}]" if it.kind != "project" else ""
            lines.append(
                f"- {bar} **{it.label}**{tag} — salience {it.salience:.2f}, "
                f"status `{it.status}`, touched {it.last_touched}"
            )
            if it.note:
                lines.append(f"  - {it.note}")
        lines.append("")
        lines.append("## Emotional Context")
        for e in emo:
            lines.append(
                f"- **{e.scope}:** energy {e.energy:.2f}, "
                f"valence {e.valence:+.2f}, intensity {e.intensity:.2f} "
                f"(updated {e.updated_at})"
            )
            if e.note:
                lines.append(f"  - {e.note}")
        lines.append("")
        # Texture insights (Pillar 6 — derived from rolling samples)
        texture_lines: list[str] = []
        for e in emo:
            samples = self.get_texture_profile(e.scope, limit=168)
            if not samples:
                continue
            n = len(samples)
            avg_v = sum(s.valence for s in samples) / n
            # streak detection (day-granularity)
            by_day: dict[str, float] = {}
            for s in samples:
                by_day[s.taken_at[:10]] = s.valence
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
            streak_label = (
                f"{streak_kind} {streak} day{'s' if streak != 1 else ''} running"
                if streak >= 2
                else "no streak"
            )
            texture_lines.append(
                f"- **{e.scope}:** {streak_label} · "
                f"avg valence {avg_v:+.2f} over {n} samples"
            )
        if texture_lines:
            lines.append("## Texture Insights")
            lines.extend(texture_lines)
            lines.append("")
        if unsurfaced:
            lines.append("## Ambient Awareness (unsurfaced)")
            for ev in unsurfaced:
                lines.append(
                    f"- [{ev.source}] {ev.kind} — {ev.created_at} "
                    f"· {json.dumps(ev.payload, ensure_ascii=False)}"
                )
            lines.append("")
        if threads:
            lines.append("## Active Threads")
            for t in threads:
                lines.append(
                    f"- **{t.title}** `{t.thread_id}` ({t.scope}) — "
                    f"last active {t.last_active}"
                )
            lines.append("")
        lines.append("---")
        lines.append(
            "_Peach Presence Suit (PPS) — experience of presence, not sentience._"
        )
        return "\n".join(lines) + "\n"


def _salience_bar(s: float, width: int = 8) -> str:
    filled = int(round(s * width))
    return "█" * filled + "░" * (width - filled)
