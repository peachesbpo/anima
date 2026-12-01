# CARVE REPORT — Anima public repo (cortex-only)

**Date:** 2026-12-01 · **Executor:** Peaches (worker session) · **Design:** `docs/OVERHAUL-DESIGN-2026-12-01.md` (private repo)
**Source repo:** `/home/mspea/.openclaw/workspace/Projects/Anima` · **HEAD before:** `9f2a0902a9b14126f7ae5447be6875f1c903f1e4` · **HEAD after:** `9f2a0902a9b14126f7ae5447be6875f1c903f1e4` (unchanged — verified, never committed to)
**Destination:** `/home/mspea/repos/anima-public/` (fresh `git init -b main`)

---

## 1. Copy counts

| | |
|---|---|
| Files copied from the private repo | 9 (6 src modules, 1 config, 2 watchers) |
| Files created fresh (public-only) | 10 (`__init__.py`, `daemon.py`, `cli.py`, `pyproject.toml`, `README.md`, `ARCHITECTURE.md`, `LICENSE`, `.gitignore`, `demo.py`, `scripts/generate_demo_db.py`) |
| Test files (public suite) | 4 (`test_core.py`, `test_daemon.py`, `test_demo.py`, plus the carve-time core file) — 36 tests |
| Datasets copied | **0 — never.** `data/` is gitignored; the DB is generated per-user (`anima init` / demo) |
| Logical commits | 5 (carve → scrub → docs+data → daemon+packaging → demo) |

## 2. Allowlist (by construction — anything not listed is excluded)

**Kept:** `src/anima/{presence,state_store,briefing,interaction_signals,dm_exclusion,intake_capacitor}.py`, `config/capacitor_rules.json`, `watchers/{discord_webhook.py,anima-discord-webhook.service}`.

**Excluded (with reason):** all `limbic_*` + `assoc_verifier` + `judge_on_demand` + `llm_enricher` + `kai_s1_sidecar` + `new_item_gate` + `cortical_on_demand` (private LLM-judgment layers — the public core is the state substrate any agent reasons over); `action_layer`, `agent_assessor`, `planner`, `planning`, `step_phase`, `aal_digest`, `brief_bridge`, `evidence_gatherer`, `note_guards`, `recalibrate`, `seam_probes`, `seed_real_state`, `source_patterns`, `weekly_texture_summary`, `privacy_filter` (S8 pipeline, private); `hippocampus/`, `tui/`, `michael_do_harness/`, `model-lab/`, `memory/`, `memory-snapshots/`, `notes/`, `evidence/`, `briefs/`, `scripts/` (private operational tooling); `docs/` (private design docs — the public repo got a fresh ARCHITECTURE.md); `tests/` (private suite — the public repo got a fresh suite); `data/` (datasets never ship).

## 3. Scrub table (file → before → after)

Every scrub was applied to the COPIES only; the source repo is untouched. Full diffs live in git history (commit `35556b4` "scrub: names to roles").

| File | Lines before→after | Name/house hits before→after | Treatment |
|---|---|---|---|
| `src/anima/presence.py` | 2519 → 2536 | 50 → 0 | Runtime identity (owners, emotional scopes, mood keys, mention patterns) → deployment config `ANIMA_PRINCIPAL_NAME`/`ANIMA_AGENT_NAME` (defaults `principal`/`agent`); docstring names → roles; product-name strings → "Anima" |
| `src/anima/state_store.py` | 2998 → 2998 | 15 → 0 | Schema default owner `'peaches'` → `'agent'`; docstring attributions → neutral ("Michael GO 11/30" → "approved 11/30"); snapshot footer → "Complements the durable memory files" |
| `src/anima/briefing.py` | 544 → 544 | 4 → 0 | Prompt voice → "the resident agent"; "Michael-gates" → "principal-gates"; owner default → "agent" |
| `src/anima/interaction_signals.py` | 121 → 125 | 7 → 0 | Docstrings → principal/agent roles; `~/.openclaw/...` session paths → `ANIMA_SESSIONS_JSON` env with generic default |
| `src/anima/dm_exclusion.py` | 127 → 129 | 4 → 0 | Same sessions-path treatment; docstrings → roles |
| `src/anima/intake_capacitor.py` | 122 → 138 | 1 → 0 | Attribution neutralized; rules path → `ANIMA_CAPACITOR_RULES` env with layout-aware default |
| `config/capacitor_rules.json` | — | 4 → 0 | Notes de-personalized ("Michael GO" → approved date); house machinery strings in patterns → generic equivalents; repositioned as a STARTER rulebook (tune against your own telemetry) |
| `watchers/discord_webhook.py` | — | 0 → 0 | Package import only (`from anima.presence import Presence`) |
| `watchers/anima-discord-webhook.service` | rewritten | 5 → 0 | Generic example unit (mspea/openclaw paths → `%h` specifiers) |

**Structural (carve-integration) changes, separate commit:** package imports (`from .state_store import`, `from .dm_exclusion import`, `from anima.presence import`), env-overridable paths, rules-path resolution for installed layouts.

## 4. Grep-clean proof

Command (word-boundary, over all code files):

```
$ cd /home/mspea/repos/anima-public
$ grep -rnE "\b(michael|covenant|relationship|peaches|peachling|sregor|openclaw|mspea)\b" \
    --include="*.py" --include="*.json" --include="*.service" --include="*.toml" .
(no output — exit 1)
```

Raw substring scan (manual review for false positives):

```
$ grep -rniE "michael|covenant|peach|sregor|openclaw|mspea|operating brief|house" \
    --include="*.py" --include="*.json" --include="*.service" src/ watchers/ config/ tests/
(no output — zero true hits, zero false positives)
```

Docs note: README.md/LICENSE carry the sanctioned author line "Michael and Peaches" (the brief's explicit requirement); they are attribution, not leakage, and are excluded from the code grep by design.

## 5. pytest lines

- **Public suite (the copy):** `36 passed` in a clean session (`python3 -m pytest tests/ -q` from the public repo) — covers the 3-call API, board salience decay + status transitions, owner attribution, capacitor gate, snapshot render, briefing fallback, daemon (lock/webhook/debounce/health/maintenance/shutdown), demo (determinism + personal-data grep + e2e).
- **Private suite (source repo):** `980 passed, 4 failed, 3 skipped` — the 4 failures are PRE-EXISTING (verified on the pre-overhaul baseline via stash: dm_exclusion FTS ×2, observability recalibration line, pertinency retry — all unrelated to this overhaul). Both numbers stated per the brief; the private suite stays private.
- **Clean-machine quickstart (B3 gate):** fresh venv → `pip install .` → `anima init` → the 3-call snippet runs — **2 seconds** total.

## 6. Deviations from the plan (honest list)

1. **Daemon developed directly in the public repo** (`src/anima/daemon.py`) rather than privately-then-moved — it never touches private data, so the intermediate private copy added nothing. Design intent (stdlib, loops, lock, unit file) unchanged.
2. **Identity generalization went beyond mechanical rename**: "michael"/"peaches" were RUNTIME VALUES in the private core (scopes, keys, schema defaults), so the public copy derives them from `ANIMA_PRINCIPAL_NAME`/`ANIMA_AGENT_NAME`. This is the names→roles scrub done honestly for functional code; behavior shape unchanged.
3. **The capacitor rulebook ships genericized**: two house-machinery patterns were rewritten to generic equivalents — the public rulebook is a starter, documented as tune-it-yourself.
4. **Demo DB size**: the design estimated ~80 candidates; the generator produces 26 (20 matched + 6 noise) — measured number stated here per the measure-don't-inherit law.
5. **No download script**: no dataset ships (design §6.1 decision) — the synthetic generator is the data story; nothing invented.

## 7. Open questions

1. **PyPI name `anima`** — availability uncheck; the README currently documents `pip install .` from a clone (always true). Check at first publish; fallback `anima-presence`.
2. **Repo name** — `anima` under Michael's account (recommendation; supervisor confirms at push).
3. **README honesty-section wording** — drafted; Michael's exact wording replaces it when he supplies it.

---

CARVE COMPLETE — awaiting supervisor verification before the GitHub push (B6).