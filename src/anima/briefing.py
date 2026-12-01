"""Briefing Stage (S5) — structured briefs at promotion.

The gap (BRIEF-BRIEFING-STAGE-2026-11-25): promotion carries only
label + note, so the planner's LLM goal derivation must infer
everything from thin context. S5 adds the missing first link: on
promotion, an LLM call enriches the item into a structured brief
(objective / scope / done_when / constraints) and the brief — not the
raw note — becomes the planner's goal-derivation input.

Degradation is honest, same law as S1's goal_source: a failed or empty
derivation stores the raw note as the brief with source='note_only'
and the item is surfaced as under-briefed (digest watch line). A
note_only brief carries no observable done_when, so no plan
consistency is enforced against it — nothing is fabricated.

Planner integration: PlanSpec/goal derivation consumes the brief's
objective + done_when; a plan that cannot honor an llm-sourced brief's
done_when (template goal, or no success_check at all) is flagged for
re-planning — S1 surfacing, reused.

Scrub support (Michael's ask): scrub_item() renders the full chain for
one item key — brief → goal (goal_source) → plan (success_check) →
current step → last action + outcome_class — read-only, so the context
can be scrubbed through the machinery end-to-end.
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger("anima.briefing")

# --- Configuration --------------------------------------------------------- #

_LLM_URL = os.environ.get(
    "ANIMA_BRIEFING_LLM_URL",
    "http://127.0.0.1:8001/v1/chat/completions",  # same endpoint as planner/assessor
)
_MODEL = os.environ.get("ANIMA_BRIEFING_MODEL", "GLM-5.3-Flash")
_TIMEOUT = int(os.environ.get("ANIMA_BRIEFING_TIMEOUT", "90"))

_SYSTEM_PROMPT = (
    "You are the Briefing Stage for Peaches, an AI presence companion. "
    "A newly promoted attention item is being briefed before planning. "
    "Derive a structured brief from the item's label, note, and linked "
    "context. Be specific and observable — 'done looks like X'. "
    "Respond with the JSON object ONLY — no preamble, no reasoning "
    "text, no explanation. Start your reply with { and end it with }."
)

_USER_TEMPLATE = """Derive a structured brief for this attention item.

Item:
  key: {item_key}
  label: {item_label}
  kind: {item_kind}
  note: {item_note}
  owner: {owner}
{linked_context}
Respond with JSON:
{{
  "objective": "<one sentence, observable: 'done looks like X'>",
  "scope": "<what is IN and what is OUT of this item's lane>",
  "done_when": "<the observable completion condition>",
  "constraints": ["<real limits only: budget, tools, authority, Michael-gates>"]
}}
Rules:
- objective and done_when must be observable from the outside — a
  plan's success check must be able to honor them.
- scope names the lane: what belongs to this item and what does NOT
  (prevents cross-workstream drift at the source).
- constraints: only real, actionable limits. Empty list if none.
- If the note is thin, give your best observable reading of the
  label's intent — never invent facts.
- Respond with ONLY the JSON object — no prose before or after.
"""


# --- Brief (the storable object) ------------------------------------------- #

@dataclass
class Brief:
    """The structured brief for one attention item (S5).

    source: 'llm' = derived by the briefing LLM; 'note_only' = the
    fallback (brief = the raw note, flagged like S1's goal_source).
    A note_only brief carries no observable done_when, so planner
    consistency is not enforced against it.
    """
    item_key: str
    objective: str
    scope: Optional[str] = None
    done_when: Optional[str] = None
    constraints: list = field(default_factory=list)
    source: str = "note_only"  # 'llm' | 'note_only'


def brief_from_note(item) -> Brief:
    """The note_only fallback: brief = the raw note, flagged.

    objective carries the note (or the label when there is no note);
    scope/done_when stay None — nothing observable is fabricated.
    """
    note = (getattr(item, "note", None) or "").strip()
    objective = note or (getattr(item, "label", None) or "").strip() or "unspecified"
    return Brief(
        item_key=item.key,
        objective=objective,
        scope=None,
        done_when=None,
        constraints=[],
        source="note_only",
    )


# --- LLM call --------------------------------------------------------------- #

def _call_llm(prompt: str) -> Optional[str]:
    """Call the local chat-completions endpoint. Returns text or None."""
    payload = {
        "model": _MODEL,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 4000,  # GLM-5.3 writes long prose preambles before the
                            # JSON (probe: first brace at ~2265 chars); 2000
                            # truncated mid-JSON on real items → note_only.
                            # 4000 covers prose + JSON with margin.
        "temperature": 0.2,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        _LLM_URL, data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
            if resp.status != 200:
                logger.warning("briefing LLM returned HTTP %d", resp.status)
                return None
            raw = resp.read().decode("utf-8")
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        logger.warning("briefing LLM unreachable: %s", e)
        return None
    except Exception as e:
        logger.warning("briefing LLM unexpected error: %s", e, exc_info=True)
        return None

    try:
        data = json.loads(raw)
        choices = data.get("choices") or []
        if not choices:
            return None
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if not (isinstance(content, str) and content.strip()):
            # Reasoning models may put the JSON in msg["reasoning"] /
            # msg["reasoning_content"] with content=None — salvage from
            # the reasoning field (same A5 fix as planner/assessor).
            for fallback_key in ("reasoning", "reasoning_content"):
                alt = msg.get(fallback_key)
                if isinstance(alt, str) and alt.strip():
                    content = alt
                    break
        if not (isinstance(content, str) and content.strip()):
            return None
        return content
    except (json.JSONDecodeError, TypeError, KeyError) as e:
        logger.warning("briefing LLM response parse error: %s", e)
        return None


def _parse_response(text: str) -> Optional[dict]:
    """Parse the LLM's JSON response. Tolerant of code fences.

    objective and done_when are REQUIRED non-empty strings — a partial
    derivation is a failed derivation (note_only), because the planner
    contract consumes exactly those two fields.
    """
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        # Not bare JSON — extract the object span (first { to last }),
        # which tolerates reasoning prose around the JSON and nested
        # arrays/objects that the flat brace-regex would miss.
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        candidate = (
            cleaned[start:end + 1]
            if start != -1 and end > start else None
        )
        if candidate is None:
            logger.warning("briefing: no JSON found: %s", text[:200])
            return None
        try:
            result = json.loads(candidate)
        except json.JSONDecodeError:
            # The model may echo multi-line note text inside the JSON
            # strings — literal control characters are invalid for the
            # default strict parser but accepted with strict=False.
            try:
                result = json.loads(candidate, strict=False)
            except json.JSONDecodeError:
                logger.warning(
                    "briefing: could not parse JSON: %s", text[:200])
                return None

    if not isinstance(result, dict):
        return None

    objective = result.get("objective")
    done_when = result.get("done_when")
    if not (isinstance(objective, str) and objective.strip()):
        logger.warning("briefing: missing/empty objective → note_only")
        return None
    if not (isinstance(done_when, str) and done_when.strip()):
        logger.warning("briefing: missing/empty done_when → note_only")
        return None

    raw_constraints = result.get("constraints") or []
    if isinstance(raw_constraints, str):
        raw_constraints = [raw_constraints]
    constraints = [
        c.strip() for c in raw_constraints
        if isinstance(c, str) and c.strip()
    ]

    scope = result.get("scope")
    if not (isinstance(scope, str) and scope.strip()):
        scope = None

    return {
        "objective": objective.strip(),
        "scope": scope,
        "done_when": done_when.strip(),
        "constraints": constraints,
    }


def _build_prompt(item, linked_context: Optional[str]) -> str:
    linked = ""
    if linked_context and linked_context.strip():
        linked = (
            "Linked context (fresh stimulus that triggered this item):\n"
            f"  {linked_context.strip()[:600]}\n"
        )
    return _USER_TEMPLATE.format(
        item_key=item.key,
        item_label=item.label,
        item_kind=item.kind,
        item_note=(item.note or "(no note)")[:600],
        owner=getattr(item, "owner", "peaches"),
        linked_context=linked,
    )


# --- Public API --------------------------------------------------------------- #

def derive_brief(item, linked_context: Optional[str] = None) -> Brief:
    """Derive a structured brief for the item.

    LLM path on success; the note_only fallback on any failure or
    empty result (never raises — degradation is a stored, flagged
    state, not an exception).
    """
    try:
        raw = _call_llm(_build_prompt(item, linked_context))
    except Exception as e:  # noqa: BLE001 — fallback is the contract
        logger.warning("briefing derivation failed for %s: %s", item.key, e)
        raw = None
    if raw:
        parsed = _parse_response(raw)
        if parsed:
            return Brief(
                item_key=item.key,
                objective=parsed["objective"],
                scope=parsed["scope"],
                done_when=parsed["done_when"],
                constraints=parsed["constraints"],
                source="llm",
            )
    logger.info("briefing using note_only fallback for %s", item.key)
    return brief_from_note(item)


def ensure_brief(store, item, linked_context: Optional[str] = None,
                 rederive: bool = False) -> Brief:
    """Return the item's brief, deriving and storing it when missing.

    The promotion-path contract (S5): generation happens only when a
    brief is missing. `rederive=True` (manual repair path) overwrites
    an existing brief with a fresh derivation — the source stamp always
    tells the truth about how the current text arrived.
    """
    if not rederive:
        existing = store.get_brief(item.key)
        if existing is not None:
            return existing
    brief = derive_brief(item, linked_context=linked_context)
    store.upsert_brief(
        item_key=item.key,
        objective=brief.objective,
        scope=brief.scope,
        done_when=brief.done_when,
        constraints=brief.constraints,
        source=brief.source,
    )
    return brief


# --- Planner consistency ------------------------------------------------------ #

def plan_consistent_with_brief(plan, brief) -> bool:
    """Can this plan honor the brief's done_when?

    Enforcement is deterministic and deliberately narrow:
      - no brief, or a note_only brief (no observable done_when)
        → nothing to enforce, consistent by default;
      - a template-goal plan under an llm brief → inconsistent by
        construction (the circular check cannot honor any done_when);
      - an llm-source plan with no success_check at all → inconsistent.
    Semantic consistency for real LLM plans is by construction: the
    derivation prompt carries the brief's objective + done_when and
    instructs the success_check to honor them.
    """
    if brief is None or (getattr(brief, "source", "note_only") != "llm"):
        return True
    if (getattr(plan, "goal_source", "llm") or "llm") == "template":
        return False
    if not (getattr(plan, "success_check", None) or "").strip():
        return False
    return True


# --- Scrub dump (read-only) ---------------------------------------------------- #

def _scrub_row(conn, sql, params=()):
    try:
        return conn.execute(sql, params).fetchone()
    except Exception:  # noqa: BLE001 — table missing / ro-locked: show gap
        return None


def scrub_item(conn, item_key: str) -> str:
    """Render the full chain for one item key, READ-ONLY.

    `conn` is a raw sqlite3 connection — the caller controls access
    mode (scripts/scrub_item.py opens mode=ro; verification runs it
    against /tmp copies). Every section degrades to an explicit gap
    line: brief → goal (goal_source) → plan (success_check) → current
    step → last action + outcome_class.
    """
    out: list[str] = []
    out.append(f"SCRUB {item_key} — briefing → goal → plan → step → action")
    out.append("=" * 72)

    item = _scrub_row(
        conn,
        "SELECT label, kind, status, owner, note FROM attention_items "
        "WHERE key=?",
        (item_key,),
    )
    if item is None:
        out.append("ITEM    (unknown key — no attention_items row)")
        out.append("(nothing else can chain without the item)")
        return "\n".join(out)
    out.append(
        f"ITEM    label={item['label']} | kind={item['kind']} | "
        f"status={item['status']} | owner={item['owner']}"
    )

    # --- BRIEF ------------------------------------------------------------- #
    brief = _scrub_row(
        conn,
        "SELECT objective, scope, done_when, constraints, source, "
        "created_at, updated_at FROM item_briefs WHERE item_key=?",
        (item_key,),
    )
    if brief is None:
        out.append("BRIEF    (none — not briefed yet; planner falls back "
                   "to the raw note)")
    else:
        import json as _json
        try:
            cons = _json.loads(brief["constraints"] or "[]")
        except (ValueError, TypeError):
            cons = []
        cons_str = "; ".join(str(c) for c in cons) if cons else "(none)"
        out.append(
            f"BRIEF    source={brief['source']} "
            f"(updated {brief['updated_at']})"
        )
        out.append(f"  objective:  {brief['objective']}")
        out.append(f"  scope:      {brief['scope'] or '(none)'}")
        out.append(f"  done_when:  {brief['done_when'] or '(none)'}")
        out.append(f"  constraints: {cons_str}")

    # --- GOAL + PLAN PHASE (post-S7 cutover) -------------------------------- #
    # The plans table is dropped; the goal lives in the goals layer and
    # the plan's intelligence in plan_phases (both item-keyed). The old
    # current_step/watching_for lines are retired.
    goal = _scrub_row(
        conn,
        "SELECT goal, success_check, goal_source, updated_at FROM goals "
        "WHERE item_key=?",
        (item_key,),
    )
    if goal is None:
        out.append("GOAL    (none — not derived yet)")
    else:
        out.append(
            f"GOAL    [{goal['goal_source'] or 'llm'}] {goal['goal']}"
        )
        out.append(f"  success_check: {goal['success_check'] or '(none)'}")

    plan_phase = _scrub_row(
        conn,
        "SELECT plan_id, source, updated_at FROM plan_phases "
        "WHERE item_key=?",
        (item_key,),
    )
    if plan_phase is None:
        out.append("PLANPH   (none — plan phase not derived yet)")
    else:
        out.append(
            f"PLANPH  {plan_phase['plan_id'][:12]}… | "
            f"source={plan_phase['source']} | "
            f"updated={plan_phase['updated_at']}"
        )

    # --- STEP PHASE (S7) ------------------------------------------------------- #
    # The ordered sequence (new chain). Rendered via a lazy import hook
    # into step_phase.scrub_section — fault-isolated so a pre-S7 DB (no
    # step_phases table) degrades to an explicit gap line, never an
    # error.
    try:
        from step_phase import scrub_section as _sp_scrub
        out.append(_sp_scrub(conn, item_key))
    except Exception:  # noqa: BLE001
        out.append("STEPPH  (unavailable — step phase render failed)")

    step = _scrub_row(
        conn,
        """SELECT id, seq, verb, detail, status, outcome_class,
                  outcome_evidence, executed_at
           FROM action_steps WHERE item_key=? ORDER BY id DESC LIMIT 1""",
        (item_key,),
    )
    if step is None:
        out.append("ACTION  (no executed steps)")
        assess = _scrub_row(
            conn,
            """SELECT proposed_action, outcome_class, status, created_at
               FROM action_assessments WHERE item_key=?
               ORDER BY id DESC LIMIT 1""",
            (item_key,),
        )
        if assess is not None:
            out.append(
                f"  last assessment: {assess['proposed_action']} "
                f"[{assess['status']}] outcome_class="
                f"{assess['outcome_class'] or 'none'}"
            )
    else:
        out.append(
            f"ACTION  last: step#{step['id']} seq={step['seq']} "
            f"[{step['verb']}] {step['detail']}"
        )
        out.append(
            f"  status={step['status']} "
            f"outcome_class={step['outcome_class'] or 'none'} "
            f"executed_at={step['executed_at'] or '(never)'}"
        )
        if step["outcome_evidence"]:
            ev = str(step["outcome_evidence"]).replace("\n", " ")[:200]
            out.append(f"  evidence: {ev}")

    # --- STALENESS ANCHORS (S8, spec §9) ----------------------------------- #
    # Each layer's derived_from_* vs its source's updated_at — the scrub
    # shows not just the chain but whether the chain is FRESH. Missing
    # layers render as "—" (the lazy derivation owns them); legacy rows
    # without an anchor render STALE (cannot prove freshness).
    anchors = _scrub_row(
        conn,
        """SELECT g.derived_from_brief_updated_at AS goal_anchor,
                  pp.derived_from_brief_updated_at AS pp_anchor,
                  pp.updated_at AS pp_updated,
                  sp.derived_from_plan_phase_updated_at AS sp_anchor,
                  sp.updated_at AS sp_updated
           FROM attention_items ai
           LEFT JOIN goals g ON g.item_key = ai.key
           LEFT JOIN plan_phases pp ON pp.item_key = ai.key
           LEFT JOIN step_phases sp ON sp.item_key = ai.key
           WHERE ai.key=?""",
        (item_key,),
    )
    if anchors is None:
        out.append("ANCHORS  (item unknown)")
    else:
        brief_updated = (brief["updated_at"] if brief is not None
                         else None)
        goal_stale = (
            anchors["goal_anchor"] is None
            or anchors["goal_anchor"] != brief_updated)
        pp_stale = (
            anchors["pp_anchor"] is None
            or anchors["pp_anchor"] != brief_updated)
        sp_stale = (
            anchors["sp_anchor"] is None
            or anchors["sp_anchor"] != anchors["pp_updated"])
        out.append(
            f"ANCHORS goal {'STALE' if goal_stale else 'ok'} | "
            f"plan phase {'STALE' if pp_stale else 'ok'} | "
            f"step phase {'STALE' if sp_stale else 'ok'}"
        )
        out.append(
            f"  goal←brief:    {anchors['goal_anchor'] or '—'} "
            f"vs {brief_updated or '—'}")
        out.append(
            f"  planph←brief:  {anchors['pp_anchor'] or '—'} "
            f"vs {brief_updated or '—'}")
        out.append(
            f"  stepph←planph: {anchors['sp_anchor'] or '—'} "
            f"vs {anchors['pp_updated'] or '—'}")

    return "\n".join(out)
