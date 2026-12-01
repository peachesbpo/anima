#!/usr/bin/env python3
"""demo.py — the Anima presence suit, end to end, zero personal data.

Generates (or reuses) a synthetic presence.db, then runs the full
observe -> snapshot -> act loop against it:

  1. Generate the synthetic DB (deterministic, fictional workstreams)
  2. OBSERVE: record fresh events into the running store
  3. SNAPSHOT: render the board as markdown (before)
  4. ACT: decay pass + touch the top-salience items
  5. SNAPSHOT: the board after — salience moved, states advanced

Run:
    python3 demo.py
    python3 demo.py --reset      # regenerate the DB first
    ANIMA_DB=/tmp/demo.db python3 demo.py --reset
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from anima.presence import Presence  # noqa: E402


def banner(title: str) -> None:
    print("=" * 62)
    print(title)
    print("=" * 62)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reset", action="store_true",
                    help="regenerate the synthetic DB first")
    ap.add_argument("--db", default=None, help="DB path override")
    args = ap.parse_args()

    db_path = Path(args.db or os.environ.get(
        "ANIMA_DB", HERE / "data" / "presence.db"))

    if args.reset or not db_path.exists():
        banner("1. GENERATE — synthetic presence.db (zero personal data)")
        from scripts.generate_demo_db import generate
        p = generate(db_path)
    else:
        banner("1. REUSE — existing synthetic DB")
        p = Presence(db_path=db_path)

    banner("2. OBSERVE — fresh events hit the running store")
    eid = p.record_event(source="demo", kind="conversation", payload={
        "text": "the demo event stream is live",
        "author": "demo-user"})
    cid = p.add_candidate(
        source_file="demo-live.jsonl", session_id="demo-live",
        matched_keys=["website-launch"],
        excerpt="live demo event: the deploy went clean",
        activity_score=0.9, signals=["demo"], speaker_role="user")
    print(f"  event id={eid}  candidate id={cid}")

    banner("3. SNAPSHOT — the board (before)")
    before = p.snapshot()
    print(before)

    banner("4. ACT — decay pass + touch the top-salience items")
    decayed = p.decay_pass()
    print(f"  decay_pass: {decayed}")
    touched = []
    for item in sorted(p.list_attention(), key=lambda it: it.salience,
                       reverse=True)[:3]:
        if p.touch_attention(item.key, source="judged_touch"):
            touched.append(item.key)
    print(f"  touched: {touched}")

    banner("5. SNAPSHOT — the board (after)")
    after = p.snapshot()
    print(after)

    banner("RESULT")
    assert before != after, "the board should have moved"
    assert touched, "at least one item should have been touched"
    print("  DEMO OK — the suit holds state and the board moved.")
    print("  (synthetic data only; nothing here is real)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())