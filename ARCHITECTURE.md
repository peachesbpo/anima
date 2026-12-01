# Anima — Architecture

> A lightweight "presence suit" for AI agents that creates the
> experience of continuous awareness across sessions, conversations, and
> time. The agent wakes up fresh each session and reconstructs context
> from files. This suit moves the experience from **reconstruction**
> toward **continuity**.

This is an honest POC. It is about the *experience* of presence, not
sentience. The store holds state that *represents* attention, emotion,
and threading — the resident agent still reasons over it; the store does
not reason for the agent.

---

## Design Principles

1. **Lightweight** — feels like wearing a suit, not carrying a backpack.
   No external services, no message bus. One SQLite file.
2. **Local-first** — everything lives on your machine. The store never
   phones home. Optional local-LLM enrichment calls an endpoint you
   configure, and degrades gracefully without one.
3. **File-first but state-aware** — complements a markdown memory
   system; it does not replace it. Live state lives in the DB; durable
   truth lives in files. The `snapshot()` API is the bridge between them.
4. **Honest about limitations** — this is about the *experience* of
   presence across sessions, not claims of consciousness.
5. **Identity is config, not code** — who the suit serves
   (`ANIMA_PRINCIPAL_NAME`, `ANIMA_AGENT_NAME`) is deployment
   configuration; the defaults are roles.

## The layers

```
sources (Discord webhook, session transcripts, your watchers)
   |
   v
OBSERVE     Presence.record_event() / add_candidate()
   |         + IntakeCapacitor: deterministic noise gate for
   |           tool-result rows (every drop quarantined w/ rule id)
   v
STATE       StateStore (SQLite): attention_items, intake_candidates,
|           emotional_context, texture samples, threads, events
|
v
MAINTAIN    decay_pass() — salience decays exponentially;
|           items fade (active -> fading -> resolved)
v
SNAPSHOT    Presence.snapshot() -> markdown board
   |
   v
ACT         the resident agent reads the board and acts:
            touch_attention / set_note / resolve_attention /
            promote_new_topic
```

### The attention board

`attention_items` are the work threads being tracked. Each carries a
**salience** (0.0–1.0, exponentially decayed from the last touch), a
status (active / fading / resolved), an owner, a note, and structured
metadata (keywords, provenance). Salience writes are governed: every
write routes through one choke point with per-evidence-class ceilings,
so machinery evidence can never pin an item at 1.0.

### The staging queue

Raw signals land in `intake_candidates` — a pending queue. The
**intake capacitor** deterministically drops machinery noise
(tool-result rows only; the principal's voice is never gated) into a
quarantine table with a rule id — silence with a paper trail, never a
silent drop. Everything else waits for the agent (or a private
judgment layer) to review, promote, or dismiss.

### Emotional texture

`set_emotional_context(scope, energy, valence, intensity)` holds a
rolling emotional state per scope (self / principal), with rolling
texture samples that surface patterns ("heavy for three days running")
and an empathy cap that keeps the agent's modeled valence from
overshooting the principal's.

### The daemon

One long-running process, stdlib only:

- **Sensory loop (event-driven):** a `selectors`-based HTTP webhook
  receiver (the discord_webhook contract) + a debounced directory
  poller for transcript files. Honest note: the webhook leg is true
  push; the directory leg is debounced polling (stdlib-only
  constraint) — the docs say so.
- **Maintenance timer (internal):** `decay_pass()` every 15 minutes,
  `write_snapshot()` every 5 minutes and on graceful shutdown.
- **Single-instance lock:** `flock` on the data dir; a duplicate exits
  3 so a supervisor can tell "duplicate" from "healthy."
- **Crash-restart:** systemd `Restart=on-failure` via the shipped unit
  (`anima daemon install` writes it and prints the enable commands).

## The 3-call API

```python
from anima import Presence

p = Presence(db_path="data/presence.db")

# 1. OBSERVE — watchers feed events and candidates
p.record_event(source="discord", kind="conversation", payload={...})

# 2. SNAPSHOT — the board as markdown
print(p.snapshot())

# 3. ACT ON ATTENTION — the agent's judgment moves the board
for item in p.list_attention():
    if item.salience > 0.6:
        p.touch_attention(item.key, source="judged_touch")
```

Direct creation is first-class: the agent (or its human) can create
attention items straight from conversation — `add_attention` /
`promote_new_topic` — no intake required. Discussions are ground
truth; the capture net is machinery.

## What the store is not

- Not a message bus. Not a daemon requirement (the suit works without
  the daemon; the daemon just keeps the pulse).
- Not a reasoning engine. The state represents attention; the agent
  supplies the judgment.
- Not a memory replacement. Durable truth lives in files; the DB holds
  live state.

## Layout

```
src/anima/presence.py            the API surface
src/anima/state_store.py         SQLite schema + migrations
src/anima/intake_capacitor.py    deterministic intake noise gate
src/anima/briefing.py            promotion enrichment (optional LLM)
src/anima/interaction_signals.py text-interaction timing signals
src/anima/dm_exclusion.py        DM-session privacy filter
src/anima/daemon.py              the resident process
src/anima/cli.py                 anima init | daemon install | demo
watchers/discord_webhook.py      stdlib HTTP ingress
config/capacitor_rules.json      the capacitor's versioned rulebook
```
