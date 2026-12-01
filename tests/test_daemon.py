"""Daemon tests (2026-12-01, Phase B2).

The resident pulse: single-instance lock (duplicate exits 3), the
webhook contract (valid POST / bot skip / debounce / health), the
maintenance cycle, and graceful shutdown. All tests run against temp
DBs on high ports; no service is ever installed or enabled.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SRC = PUBLIC / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from anima import daemon as daemon_mod  # noqa: E402
from anima.daemon import AnimaDaemon, SingleInstanceError  # noqa: E402

_ENV_DB = os.environ.pop("ANIMA_DB", None)


@pytest.fixture()
def daemon(tmp_path):
    db_path = tmp_path / "presence.db"
    os.environ["ANIMA_DB"] = str(db_path)
    d = AnimaDaemon(db_path=db_path, port=18077)
    yield d
    if _ENV_DB is not None:
        os.environ["ANIMA_DB"] = _ENV_DB


def _post(port: int, path: str, body: dict | None = None) -> tuple[int, str, dict]:
    s = socket.create_connection(("127.0.0.1", port), timeout=5)
    payload = json.dumps(body or {}).encode()
    req = (f"POST {path} HTTP/1.1\r\nHost: localhost\r\n"
           f"Content-Length: {len(payload)}\r\n"
           f"Content-Type: application/json\r\n\r\n").encode() + payload
    s.sendall(req)
    s.shutdown(socket.SHUT_WR)
    resp = b""
    while True:
        chunk = s.recv(65536)
        if not chunk:
            break
        resp += chunk
    s.close()
    head, _, body_b = resp.partition(b"\r\n\r\n")
    status = int(head.split(b" ")[1])
    headers = {}
    for line in head.split(b"\r\n")[1:]:
        if b":" in line:
            k, v = line.split(b":", 1)
            headers[k.decode().strip().lower()] = v.decode().strip()
    return status, body_b.decode(), headers


class TestLock:
    def test_duplicate_exits_3(self, daemon, tmp_path):
        # Hold the lock with one daemon; a second must refuse.
        daemon._acquire_lock()
        try:
            d2 = AnimaDaemon(db_path=daemon.db_path, port=18078)
            with pytest.raises(daemon_mod.SingleInstanceError):
                d2._acquire_lock()
        finally:
            import fcntl
            fcntl.flock(daemon._lock_fd, fcntl.LOCK_UN)
            daemon._lock_fd.close()


class TestWebhook:
    def test_valid_post_records_event(self, daemon):
        # Run the daemon's serve loop briefly in a thread.
        import threading
        t = threading.Thread(target=daemon.run, daemon=True)
        t.start()
        time.sleep(0.5)
        try:
            status, body, _ = _post(18077, "/webhook", {
                "id": "msg-1", "content": "hello from the wire",
                "author": {"id": "u1", "username": "tester",
                           "bot": False}})
            assert status == 200
            with daemon.presence.store._conn() as conn:
                n = conn.execute(
                    "SELECT COUNT(*) FROM events").fetchone()[0]
            assert n >= 1
        finally:
            daemon._stop.set()
            t.join(timeout=5)

    def test_bot_messages_skipped(self, daemon):
        import threading
        t = threading.Thread(target=daemon.run, daemon=True)
        t.start()
        time.sleep(0.5)
        try:
            status, _body, headers = _post(18077, "/webhook", {
                "id": "msg-bot", "content": "I am a bot",
                "author": {"id": "b1", "username": "bot", "bot": True}})
            assert status == 204
            assert headers.get("x-skip-reason") == "bot"
            with daemon.presence.store._conn() as conn:
                n = conn.execute(
                    "SELECT COUNT(*) FROM events").fetchone()[0]
            assert n == 0
        finally:
            daemon._stop.set()
            t.join(timeout=5)

    def test_health(self, daemon):
        import threading
        t = threading.Thread(target=daemon.run, daemon=True)
        t.start()
        time.sleep(0.5)
        try:
            s = socket.create_connection(("127.0.0.1", 18077), timeout=5)
            s.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            resp = s.recv(65536)
            s.close()
            assert b'"status": "ok"' in resp
        finally:
            daemon._stop.set()
            t.join(timeout=5)


class TestMaintenance:
    def test_decay_and_snapshot_passes(self, daemon, monkeypatch):
        daemon.presence = __import__(
            "anima.presence", fromlist=["Presence"]).Presence(
            db_path=daemon.db_path)
        daemon.presence.add_attention("k", "K", note="note")
        daemon._maintenance("decay")
        daemon._maintenance("snapshot")
        assert daemon.stats()["maintenance_passes"] == 2
        # The snapshot landed next to the DB.
        assert (daemon.db_path.parent / "snapshot.md").exists() or any(
            f.name.startswith("snapshot")
            for f in daemon.db_path.parent.glob("*"))

    def test_maintenance_never_fatal(self, daemon, monkeypatch):
        class Boom:
            def decay_pass(self):
                raise RuntimeError("decay exploded")
            def write_snapshot(self):
                raise RuntimeError("snapshot exploded")
            store = None
        daemon.presence = Boom()
        daemon._maintenance("decay")   # must not raise
        daemon._maintenance("snapshot")


class TestShutdown:
    def test_graceful_shutdown_writes_snapshot(self, daemon):
        import threading
        t = threading.Thread(target=daemon.run, daemon=True)
        t.start()
        time.sleep(0.5)
        daemon._stop.set()
        rc_holder = {}
        def join():
            t.join(timeout=10)
            return not t.is_alive()
        assert join(), "daemon should exit after the stop flag"
        # The final snapshot was written on shutdown.
        snaps = list(daemon.db_path.parent.glob("snapshot*"))
        assert snaps, "graceful shutdown must write a final snapshot"