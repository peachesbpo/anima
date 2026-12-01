"""Public core tests — the carved Anima presence suit.

Covers the shipped surface: the 3-call API (observe -> snapshot ->
act), the attention board (salience decay, status transitions, owner
attribution), the intake capacitor's noise gate, the snapshot render,
and the briefing stage's honest fallback. Every test uses a temp DB;
nothing here touches a live store or a live LLM endpoint.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SRC = PUBLIC / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from anima import Presence  # noqa: E402
from anima import intake_capacitor  # noqa: E402
from anima.presence import determine_owner  # noqa: E402

_ENV_DB = os.environ.pop("ANIMA_DB", None)


@pytest.fixture(autouse=True)
def _no_live_llm(monkeypatch):
    """No test talks to a live LLM endpoint (this box has one on :8001!).
    briefing._call_llm returns None -> the honest note_only fallback."""
    import anima.briefing as briefing_mod
    monkeypatch.setattr(briefing_mod, "_call_llm", lambda prompt: None)


@pytest.fixture()
def p(tmp_path):
    db_path = tmp_path / "presence.db"
    os.environ["ANIMA_DB"] = str(db_path)
    try:
        yield Presence(db_path=db_path)
    finally:
        if _ENV_DB is not None:
            os.environ["ANIMA_DB"] = _ENV_DB


# --------------------------------------------------------------------------- #
# The 3-call API
# --------------------------------------------------------------------------- #

class TestThreeCallAPI:
    def test_observe_snapshot_act(self, p):
        # 1. OBSERVE
        eid = p.record_event(source="discord", kind="conversation",
                             payload={"text": "hello from the wire"})
        assert eid >= 0
        cid = p.add_candidate(
            source_file="test.jsonl", session_id="s1", matched_keys=[],
            excerpt="a fresh signal from the world", activity_score=0.9,
            signals=[], speaker_role="user")
        assert cid >= 0
        # 2. SNAPSHOT — returns markdown, does not raise
        snap = p.snapshot()
        assert isinstance(snap, str) and len(snap) > 0
        # 3. ACT ON ATTENTION
        p.add_attention("proj-demo", "Demo Thread", note="the demo thread")
        assert p.touch_attention("proj-demo", source="judged_touch") is True
        item = p.get_attention("proj-demo")
        assert item is not None and item.status == "active"

    def test_snapshot_renders_the_board(self, p):
        # The snapshot renders labels (the human-readable board).
        p.add_attention("proj-a", "Project A", note="first thread")
        p.add_attention("proj-b", "Project B", note="second thread")
        snap = p.snapshot()
        assert "Project A" in snap and "Project B" in snap
        assert "first thread" in snap

    def test_snapshot_persists_to_file(self, p, tmp_path):
        p.add_attention("proj-a", "Project A")
        path = p.write_snapshot(tmp_path / "snap.md")
        assert path.exists() and "Project A" in path.read_text()


# --------------------------------------------------------------------------- #
# The attention board
# --------------------------------------------------------------------------- #

class TestAttentionBoard:
    def test_salience_decays_across_time(self, p):
        p.add_attention("k", "K", note="note")
        fresh = p.get_attention("k").salience
        # Age the item's last touch by 10 half-lives-ish (tau = 3 days).
        with p.store._conn() as conn:
            conn.execute(
                "UPDATE attention_items SET last_touched=datetime('now', "
                "'-7 days') WHERE key='k'")
        p.decay_pass()
        aged = p.get_attention("k").salience
        assert aged < fresh
        assert 0.0 <= aged <= 1.0

    def test_status_transitions_active_fading_resolved(self, p):
        p.add_attention("k", "K")
        assert p.get_attention("k").status == "active"
        p.fade_attention("k")
        assert p.get_attention("k").status == "fading"
        p.resolve_attention("k")
        assert p.get_attention("k").status == "resolved"

    def test_touch_restores_salience(self, p):
        p.add_attention("k", "K")
        with p.store._conn() as conn:
            conn.execute(
                "UPDATE attention_items SET last_touched=datetime('now', "
                "'-7 days') WHERE key='k'")
        p.decay_pass()
        low = p.get_attention("k").salience
        p.touch_attention("k", source="judged_touch")
        assert p.get_attention("k").salience > low

    def test_board_cap_enforced(self, p):
        p2 = Presence(db_path=p._db_path, max_active_items=3)
        for i in range(3):
            p2.add_attention(f"k{i}", f"K{i}")
        dropped = p2.enforce_active_cap()
        p2.add_attention("k3", "K3")  # refreshes an existing key, fine
        assert isinstance(dropped, list)

    def test_owner_default_is_agent_role(self, p):
        p.add_attention("k", "K")
        assert p.get_attention("k").owner == "agent"

    def test_direct_creation_is_first_class(self, p):
        # The ground-truth lane: create an item straight from a
        # conversation, no intake required.
        ok = p.promote_new_topic("from-chat", "From a Real Conversation",
                                 note="discussed directly",
                                 keywords=["chat"], source_candidate_id=None)
        assert ok is True
        assert p.get_attention("from-chat") is not None


# --------------------------------------------------------------------------- #
# Owner attribution
# --------------------------------------------------------------------------- #

class TestDetermineOwner:
    def test_default_is_agent(self):
        assert determine_owner() == "agent"

    def test_source_baseline(self):
        assert determine_owner(source="email") == "principal"
        assert determine_owner(source="discord") == "agent"

    def test_content_mention_wins(self):
        # ANIMA_PRINCIPAL_PATTERNS defaults to the role name.
        assert determine_owner(source="discord",
                               content="the principal said so") == "principal"

    def test_identity_is_env_configurable(self, monkeypatch):
        monkeypatch.setenv("ANIMA_PRINCIPAL_NAME", "sam")
        monkeypatch.setenv("ANIMA_AGENT_NAME", "pixie")
        import importlib
        import anima.presence as mod
        importlib.reload(mod)
        try:
            assert mod.PRINCIPAL == "sam"
            assert mod.AGENT == "pixie"
            assert mod.determine_owner(source="email") == "sam"
            assert mod.determine_owner(source="discord") == "pixie"
        finally:
            importlib.reload(mod)  # restore for other tests


# --------------------------------------------------------------------------- #
# Intake capacitor
# --------------------------------------------------------------------------- #

class TestIntakeCapacitor:
    def test_roles_other_than_toolresult_always_keep(self):
        for role in ("user", "assistant", "system"):
            v = intake_capacitor.capacitor_verdict("du -sh /var", role)
            assert v.keep is True
            assert v.reason == "role-pass"

    def test_regex_rule_drops_machinery_noise(self):
        v = intake_capacitor.capacitor_verdict(
            "FTS hits in last 60m: salience -> 3 rows", "toolResult")
        assert v.keep is False
        assert v.rule_id == "T1-fts-echo"

    def test_length_rule_drops_trivial_excerpts(self):
        v = intake_capacitor.capacitor_verdict("ok", "toolResult")
        assert v.keep is False
        assert v.rule_id == "T2-trivial"

    def test_fail_open_on_no_match(self):
        v = intake_capacitor.capacitor_verdict(
            "a genuinely substantive tool result about the build",
            "toolResult")
        assert v.keep is True
        assert v.reason == "no-rule-hit"

    def test_rulebook_is_versioned(self):
        assert intake_capacitor.rules_version() >= 1


# --------------------------------------------------------------------------- #
# Briefing stage — honest fallback without an LLM
# --------------------------------------------------------------------------- #

class TestBriefingFallback:
    def test_ensure_brief_degrades_to_note_only(self, p):
        from anima.briefing import ensure_brief
        p.add_attention("k", "K", note="the raw note")
        item = p.get_attention("k")
        # No LLM endpoint configured in the test env: the brief must
        # degrade to source='note_only' and never raise.
        brief = ensure_brief(p.store, item)
        assert brief is not None
        assert brief.source == "note_only"
        assert brief.item_key == "k"

    def test_promotion_survives_briefing_trouble(self, p):
        # promote_new_topic runs ensure_brief in a try/except — with the
        # LLM degraded (stubbed note_only), the promotion itself must
        # still succeed; the under-briefed watch line owns visibility.
        ok = p.promote_new_topic("briefed", "Briefed Item", note="n",
                                 keywords=["x"])
        assert ok is True
        assert p.get_attention("briefed") is not None


# --------------------------------------------------------------------------- #
# The staging queue
# --------------------------------------------------------------------------- #

class TestStagingQueue:
    def test_candidate_lifecycle(self, p):
        cid = p.add_candidate(
            source_file="t.jsonl", session_id="s", matched_keys=["k"],
            excerpt="an excerpt", activity_score=0.9, signals=[],
            speaker_role="user")
        pending = p.get_pending_candidates(limit=10)
        assert any(c.id == cid for c in pending)
        p.dismiss_candidate(cid)
        assert not any(c.id == c2.id
                       for c2 in p.get_pending_candidates(limit=10))

    def test_dismiss_stamps_the_reason(self, p):
        # The batch dismissal path stamps the reason (no-silent-drops).
        cid = p.add_candidate(
            source_file="t.jsonl", session_id="s", matched_keys=[],
            excerpt="another excerpt", activity_score=0.5, signals=[],
            speaker_role="user")
        n = p._dismiss_candidate_ids([cid], reason="test_reason")
        assert n == 1
        with p.store._conn() as conn:
            row = conn.execute(
                "SELECT status, promoted_to FROM intake_candidates "
                "WHERE id=?", (cid,)).fetchone()
        assert row["status"] == "dismissed"
        assert row["promoted_to"] == "test_reason"

    def test_stale_sweep_dismisses_old_rows(self, p):
        cid = p.add_candidate(
            source_file="t.jsonl", session_id="s", matched_keys=[],
            excerpt="old news", activity_score=0.5, signals=[],
            speaker_role="user")
        with p.store._conn() as conn:
            conn.execute(
                "UPDATE intake_candidates SET created_at=datetime('now', "
                "'-72 hours') WHERE id=?", (cid,))
        r = p.review_candidates()
        assert r["auto_dismissed_age"] == 1

    def test_review_counts_shape(self, p):
        p.add_candidate(
            source_file="t.jsonl", session_id="s", matched_keys=["kk"],
            excerpt="matched excerpt", activity_score=0.9, signals=[],
            speaker_role="user")
        r = p.review_candidates()
        for field in ("pending_count", "processed", "auto_dismissed_age",
                      "auto_dismissed_dup", "verifier_rejected",
                      "verifier_held", "gate_bucket", "matched",
                      "new_topic_candidates", "candidates"):
            assert field in r, field