#!/usr/bin/env python3
"""
Intake Capacitor v1 — deterministic noise gate for the limbic intake
stream (Michael GO 2026-11-29 17:01 EST).

Standard: "noise doesn't touch a single neuron." A dropped candidate
never reaches embedding, never reaches the LLM enricher, never writes an
``intake_candidates`` row. Every drop carries a rule ID and lands in the
``capacitor_quarantine`` table — silence with a paper trail, never a
silent drop.

Design contract:
  - Pure function. No I/O, no LLM, no DB access.
  - Only gates ``speaker_role='toolResult'``. user/assistant/system rows
    ALWAYS keep (the principal's voice is never gated by machinery rules).
  - Fail-open: no rule match => keep. False drops are worse than false
    keeps at this stage; the A/B re-run after this lands tells us what's
    left and we tighten then.
  - Rules live in ``config/capacitor_rules.json`` (versioned), loaded at
    import and cached. Bump the version in the JSON when the rulebook
    changes — quarantine rows record which version dropped them.

Excerpt shape note: the limbic processor builds excerpts as single-line
strings (``text.strip().replace("\\n", " ")``, truncated to 300 chars),
so ``^`` anchors only match at string start. Patterns are compiled with
no flags — case-sensitive, per the brief.
"""

from __future__ import annotations

import os

import json
import re
from dataclasses import dataclass
from pathlib import Path

def _rules_path() -> Path:
    """ANIMA_CAPACITOR_RULES > repo-root config/ (source checkouts) >
    package-adjacent config/ (installed layouts)."""
    env = os.environ.get("ANIMA_CAPACITOR_RULES")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for ancestor in here.parents:
        candidate = ancestor / "config" / "capacitor_rules.json"
        if candidate.exists():
            return candidate
    return here.parent.parent / "config" / "capacitor_rules.json"


RULES_PATH = _rules_path()


@dataclass
class CapacitorVerdict:
    keep: bool
    rule_id: str | None   # None when kept
    reason: str


# (version, rules) where rules is a list of
# (rule_id, rule_type, compiled_pattern_or_min_len, description).
_RULES_CACHE: tuple[int, list] | None = None


def _load_rules() -> tuple[int, list]:
    global _RULES_CACHE
    if _RULES_CACHE is None:
        raw = json.loads(RULES_PATH.read_text(encoding="utf-8"))
        version = int(raw.get("version", 1))
        compiled: list = []
        for rule in raw["rules"]:
            rid = rule["id"]
            rtype = rule["type"]
            desc = rule.get("description", "")
            if rtype == "regex":
                compiled.append((rid, "regex", re.compile(rule["pattern"]), desc))
            elif rtype == "length":
                compiled.append((rid, "length", int(rule["min_len"]), desc))
            else:
                raise ValueError(
                    f"capacitor rule {rid!r}: unknown type {rtype!r}"
                )
        _RULES_CACHE = (version, compiled)
    return _RULES_CACHE


def reload_rules() -> tuple[int, list]:
    """Drop the cache and re-read the rulebook (tests / live tuning)."""
    global _RULES_CACHE
    _RULES_CACHE = None
    return _load_rules()


def rules_version() -> int:
    """Version of the currently loaded rulebook (stamped on quarantined rows)."""
    return _load_rules()[0]


def capacitor_verdict(excerpt: str, speaker_role: str) -> CapacitorVerdict:
    """Deterministic noise gate. Only gates speaker_role='toolResult'.
    user/assistant/system rows ALWAYS keep (rule_id=None, reason='role-pass').
    No rule match -> keep (rule_id=None, reason='no-rule-hit').
    First rule match in rulebook order wins (that rule owns the drop)."""
    if speaker_role != "toolResult":
        return CapacitorVerdict(keep=True, rule_id=None, reason="role-pass")

    _version, rules = _load_rules()
    text = excerpt or ""
    stripped_len = len(text.strip())

    for rule_id, rtype, payload, _desc in rules:
        if rtype == "regex":
            if payload.search(text):
                return CapacitorVerdict(
                    keep=False, rule_id=rule_id, reason=f"match:{rule_id}",
                )
        elif rtype == "length":
            if stripped_len < payload:
                return CapacitorVerdict(
                    keep=False, rule_id=rule_id,
                    reason=f"short:{stripped_len}<{payload}",
                )

    return CapacitorVerdict(keep=True, rule_id=None, reason="no-rule-hit")


if __name__ == "__main__":
    # Tiny self-check: rulebook loads and the contract holds.
    _v, _rules = _load_rules()
    assert rules_version() >= 1
    assert capacitor_verdict("hello world", "user").keep is True
    assert capacitor_verdict("hello world", "assistant").keep is True
    _vllm = '{"object":"list","data":[{"id":"GLM-5.3-Flash"}]}'
    _v2 = capacitor_verdict(_vllm, "toolResult")
    assert _v2.keep is False and _v2.rule_id == "T1-model-list", _v2
    print(f"intake_capacitor: rulebook v{_v} OK ({len(_rules)} rules)")
