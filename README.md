# Anima — a presence suit for AI agents

Anima gives an AI agent **continuity of attention** across sessions. One
SQLite file holds the state that represents what the agent is attending
to, how conversations feel, and which threads connect — so an agent that
wakes up fresh each session can experience *continuity* instead of
reconstruction.

It is a "suit," not a brain: lightweight to wear, honest about what it
is. The store holds state that *represents* attention — the resident
agent still reasons over it. This is an experience of presence, not
sentience.

## Why local

- **One file.** No external services, no daemon required (though one
  ships), no message bus. `data/presence.db` is the whole substrate.
- **Private by construction.** Everything lives on your machine. The
  store never phones home; the only network calls in the box are optional
  local-LLM enrichment you configure yourself.
- **Stdlib only.** The core has zero external dependencies — Python
  3.10+ and nothing else.

## The 3-call loop

Wire it into any agent loop:

```python
from anima import Presence

p = Presence(db_path="data/presence.db")                 # one-time

p.record_event(source="discord", kind="conversation",    # 1. OBSERVE
               payload={"text": "...", "author": "..."})

print(p.snapshot())                                      # 2. SNAPSHOT

for item in p.list_attention():                          # 3. ACT
    if item.salience > 0.6:
        p.touch_attention(item.key, source="judged_touch")
```

## Install

```bash
pip install .            # from a clone
anima init               # creates ./data/presence.db
```

Or without installing: clone, `cd` in, and `python3 demo.py` — the demo
builds a synthetic database and runs the full loop end to end.

## Run the daemon (optional)

The suit pulses on its own — a resident process with an event-driven
sensory loop (webhook + directory watcher) and an internal maintenance
timer (decay, snapshots). No cron expression to configure:

```bash
anima daemon install     # writes the systemd user unit + prints next steps
```

## What's inside

| Piece | What it does |
|---|---|
| `Presence` | The API surface: observe, snapshot, act on attention |
| `StateStore` | The SQLite schema + migrations (self-contained) |
| `IntakeCapacitor` | Deterministic intake noise gate (tool-result rows only; every drop quarantined with a rule id) |
| `discord_webhook` watcher | A stdlib HTTP listener that feeds `record_event` from Discord |
| `anima daemon` | Resident process: sensory loop + maintenance timer |

## Honesty section

- The suit holds state that **represents** attention, emotion, and
  threading. It does not constitute a self, and it does not reason for
  the agent.
- Salience decays exponentially and items fade and resolve — the model
  is a designed metaphor, not a claim about consciousness.
- The private deployment this grew from runs additional LLM-judged
  layers (association verification, a new-item gate). Those are
  deliberate product boundaries, not secrets: this public core is the
  state substrate any agent can reason over, with or without a model.
- Identity is deployment config: `ANIMA_PRINCIPAL_NAME` /
  `ANIMA_AGENT_NAME` default to the roles `principal` / `agent`.

## Credits

Built by **Michael and Peaches** — a human and an agent building the
suit together. The design grew inside a private, personal deployment
(the "house") before being carved down to this general core; the daily
use of that private deployment shaped every piece of it. Any vendored
snippets carry their licenses in-place; the rest is original MIT code
(see LICENSE).
