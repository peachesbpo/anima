"""Anima — a local-first presence suit for AI agents.

One SQLite file holds the state that represents attention, emotional
texture, and threads, so an agent that wakes up fresh each session can
experience continuity instead of reconstruction.

The 3-call loop: observe -> snapshot -> act on attention.

    from anima import Presence
    p = Presence(db_path="data/presence.db")
    p.record_event(source="discord", kind="conversation", payload={...})
    print(p.snapshot())
    for item in p.list_attention():
        if item.salience > 0.6:
            p.touch_attention(item.key, source="judged_touch")

Honest about what it is: an *experience* of presence, not sentience.
The store holds state that *represents* attention; the resident agent
still reasons over it. See ARCHITECTURE.md.
"""

from .presence import Presence

__all__ = ["Presence"]
__version__ = "0.1.0"
