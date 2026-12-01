"""Demo + synthetic DB generator tests (2026-12-01, Phase B4).

The demo must be runnable with zero personal data: the generator is
deterministic, the generated DB contains no private content (grep
proof over a DB dump), and demo.py runs the observe -> snapshot ->
act loop end to end.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SRC = PUBLIC / "src"
SCRIPTS = PUBLIC / "scripts"
for _p in (str(SRC), str(SCRIPTS), str(PUBLIC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from anima.presence import Presence  # noqa: E402
from generate_demo_db import generate  # noqa: E402

# Patterns that must NEVER appear in the generated demo data.
SCRUB_PATTERNS = ["michael", "peaches", "covenant", "relationship",
                  "sregor", "openclaw", "mspea", "hydroponics"]


def _db_fingerprint(p: Presence) -> str:
    """Content fingerprint ignoring volatile timestamps."""
    import json
    with p.store._conn() as conn:
        items = sorted(r[0] for r in conn.execute(
            "SELECT key || '|' || label || '|' || status "
            "FROM attention_items").fetchall())
        cands = sorted(r[0] for r in conn.execute(
            "SELECT excerpt || '|' || activity_score "
            "FROM intake_candidates").fetchall())
    return json.dumps({"items": items, "cands": cands}, ensure_ascii=False)


def test_generator_is_deterministic(tmp_path):
    p1 = generate(tmp_path / "a.db", seed=7)
    p2 = generate(tmp_path / "b.db", seed=7)
    assert _db_fingerprint(p1) == _db_fingerprint(p2)


def test_generator_seed_changes_content(tmp_path):
    p1 = generate(tmp_path / "a.db", seed=7)
    p2 = generate(tmp_path / "b.db", seed=8)
    assert _db_fingerprint(p1) != _db_fingerprint(p2)


def test_generated_db_has_zero_personal_data(tmp_path):
    db_path = tmp_path / "presence.db"
    p = generate(db_path)
    # Dump every text column and grep the scrub patterns.
    with p.store._conn() as conn:
        texts: list[str] = []
        for table, col in (("attention_items", "key"),
                           ("attention_items", "label"),
                           ("attention_items", "note"),
                           ("intake_candidates", "excerpt"),
                           ("emotional_context", "scope")):
            try:
                rows = conn.execute(f"SELECT {col} FROM {table}").fetchall()
                texts.extend(str(r[0]) for r in rows)
            except Exception:
                continue  # table absent in this schema version
    blob = "\n".join(texts).lower()
    for pattern in SCRUB_PATTERNS:
        assert pattern not in blob, f"personal pattern leaked: {pattern}"


def test_generated_db_shape(tmp_path):
    p = generate(tmp_path / "presence.db")
    items = p.list_attention(include_resolved=True)
    assert len(items) >= 12
    statuses = {it.status for it in items}
    assert "fading" in statuses and "resolved" in statuses
    with p.store._conn() as conn:
        cands = conn.execute(
            "SELECT COUNT(*) FROM intake_candidates").fetchone()[0]
    assert cands >= 20


def test_demo_end_to_end(tmp_path):
    env = dict(os.environ)
    env["ANIMA_DB"] = str(tmp_path / "presence.db")
    env["PYTHONPATH"] = str(PUBLIC / "src")
    r = subprocess.run(
        [sys.executable, str(PUBLIC / "demo.py"), "--reset"],
        capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "DEMO OK" in r.stdout
    assert "the board should have moved" not in r.stderr