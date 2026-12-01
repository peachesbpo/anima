#!/usr/bin/env python3
"""generate_demo_db.py — a synthetic presence.db with zero personal data.

Deterministic (fixed seed), stdlib-only. Produces fake attention items,
intake candidates, and emotional-texture samples about fictional
workstreams — no real people, no house data, no private keys. The demo
runs against this DB end to end.

Usage:
    python3 scripts/generate_demo_db.py [--db PATH] [--seed N]
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SRC = PUBLIC / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from anima.presence import Presence  # noqa: E402

# Fictional workstreams — nothing here refers to a real person or place.
ITEMS = [
    ("kitchen-remodel", "Kitchen Remodel", "project",
     "Counter quotes in; backsplash decision pending"),
    ("website-launch", "Personal Website Launch", "project",
     "About page copy drafted; domain renewals due"),
    ("license-renewal", "Driver's License Renewal", "ops",
     "Appointment booked; documents to gather"),
    ("garden-start", "Spring Garden Start", "project",
     "Seed order placed; beds need turning"),
    ("family-reunion", "Family Reunion Planning", "relational",
     "Venue shortlist; potluck sign-up sheet circulating"),
    ("bike-tuneup", "Bike Tune-Up", "ops",
     "Brake pads ordered; tune-up scheduled"),
    ("photo-archive", "Photo Archive Sort", "fun",
     "Sorting 2019-2021 shots into albums"),
    ("book-club", "Book Club", "relational",
     "Next pick announced; hosting rotation set"),
    ("home-backup", "Home Server Backup Audit", "ops",
     "Snapshot integrity verified; offsite copy pending"),
    ("lesson-plans", "Weekend Lesson Plans", "project",
     "Two sessions outlined; materials list half done"),
    ("trail-map", "Local Trail Map Project", "fun",
     "GPS traces collected; naming pass underway"),
    ("car-maintenance", "Car Maintenance Schedule", "ops",
     "Oil change done; tires next month"),
]

CANDIDATE_EXCERPTS = {
    "kitchen-remodel": [
        "Got the quartz quote back — it's within budget if we skip the waterfall edge",
        "The tile place had a backsplash sample that matches the cabinets",
        "Contractor can start in three weeks if we sign by Friday",
    ],
    "website-launch": [
        "About page copy is drafted, needs one edit pass",
        "The domain renewal email came in — two names expire next month",
        "Deployed the new header; the mobile nav still sticks",
    ],
    "license-renewal": [
        "Renewal appointment confirmed for Tuesday morning",
        "Need to bring the utility bill as proof of address",
    ],
    "garden-start": [
        "Tomato and basil seeds ordered",
        "Turned the beds; the soil is finally workable",
    ],
    "family-reunion": [
        "The lodge has rooms blocked under our name until the 15th",
        "Aunt sent the potluck sign-up sheet — claim a dish",
    ],
    "bike-tuneup": [
        "Brake pads arrived; the rear derailleur still clicks",
    ],
    "photo-archive": [
        "Finished 2020 — the album count is at nine",
    ],
    "book-club": [
        "Next month's pick is locked; we host in three weeks",
    ],
    "home-backup": [
        "Integrity check passed on all snapshots",
        "The offsite copy drive is still at the office",
    ],
    "lesson-plans": [
        "Outlined both weekend sessions",
    ],
    "trail-map": [
        "Three new GPS traces imported",
    ],
    "car-maintenance": [
        "Oil change done; rotation due with the tires",
    ],
}

NOISE_EXCERPTS = [
    "deploy queue drained: 41 jobs, 0 failures",
    "nightly backup completed in 14m",
    "temperature 22.4C humidity 41% — nominal",
    "linter run: 3 warnings, all pre-existing",
    "cache hit rate 97.2% over the last hour",
    "disk usage steady at 61%",
]

TEXTURES = [
    ("self", 0.7, 0.2, 0.4),
    ("principal", 0.6, 0.5, 0.5),
]


def generate(db_path: Path, seed: int = 7) -> Presence:
    rng = random.Random(seed)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    p = Presence(db_path=db_path)

    for key, label, kind, note in ITEMS:
        p.add_attention(key, label, kind=kind, note=note,
                        metadata={"keywords": key.split("-")})

    # Fading + resolved states for a realistic board.
    p.fade_attention("photo-archive")
    p.resolve_attention("car-maintenance")

    cid = 0
    for key, excerpts in CANDIDATE_EXCERPTS.items():
        for excerpt in excerpts:
            cid += 1
            p.add_candidate(
                source_file=f"demo-session-{cid % 3}.jsonl",
                session_id=f"demo-sess-{cid % 5}",
                matched_keys=[key] if rng.random() < 0.7 else [],
                excerpt=excerpt,
                activity_score=round(rng.uniform(0.55, 0.95), 2),
                signals=["demo"],
                speaker_role="user",
            )
    for i, excerpt in enumerate(NOISE_EXCERPTS):
        p.add_candidate(
            source_file="demo-telemetry.jsonl",
            session_id="demo-sys",
            matched_keys=[],
            excerpt=excerpt,
            activity_score=round(rng.uniform(0.3, 0.75), 2),
            signals=["toolResult"],
            speaker_role="toolResult",
        )

    for scope, energy, valence, intensity in TEXTURES:
        p.set_emotional_context(scope, energy=energy, valence=valence,
                                intensity=intensity)
    return p


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Generate a synthetic presence.db (zero personal data)")
    ap.add_argument("--db", default="data/presence.db")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    db_path = Path(args.db)
    if db_path.exists():
        db_path.unlink()
    p = generate(db_path, seed=args.seed)
    items = len(p.list_attention(include_resolved=True))
    with p.store._conn() as conn:
        cands = conn.execute(
            "SELECT COUNT(*) FROM intake_candidates").fetchone()[0]
    print(f"synthetic DB ready: {db_path}")
    print(f"  attention items: {items}  candidates: {cands}")
    print("  (deterministic; no real people, places, or private data)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())