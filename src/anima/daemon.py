#!/usr/bin/env python3
"""anima daemon — the resident pulse (2026-12-01, Phase B2).

The product claim "not a cron sweep" is literally true here: one
long-running, stdlib-only process with two loops in it —

  SENSORY LOOP (event-driven)
    - HTTP webhook receiver (selectors-based, 127.0.0.1:8077 by default;
      the discord_webhook contract: POST /webhook, GET /health,
      bot-skip, 1.5s per-message debounce) — true push.
    - Directory poller thread (2s tick, 2s per-file debounce) over the
      configured watch dirs — debounced pull (the honest stdlib limit:
      no inotify; the docs say so).
    Both feed Presence.record_event() — the daemon OBSERVES. It does
    not judge: any LLM judgment layers live outside this process.

  MAINTENANCE CYCLE (internal timer — the user never configures a
  schedule)
    - decay_pass() every 15 min
    - write_snapshot() every 5 min and on graceful shutdown
    - a digest line per pass (events observed, queue depth)

Single-instance lock: flock on <data>/anima-daemon.lock; a duplicate
exits 3 (supervisors distinguish "duplicate" from "healthy";
Restart=on-failure won't loop on it). Crash-restart is the unit file's
Restart=on-failure. Graceful shutdown: SIGTERM/SIGINT -> final
snapshot -> release lock -> exit 0.

Env:
  ANIMA_DB             presence DB path (default ./data/presence.db)
  ANIMA_DAEMON_PORT    webhook port (default 8077)
  ANIMA_WATCH_DIRS     comma-separated dirs to poll (default: none)
  ANIMA_DECAY_MIN      decay interval minutes (default 15)
  ANIMA_SNAPSHOT_MIN   snapshot interval minutes (default 5)
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import signal
import selectors
import socket
import sys
import threading
import time
from pathlib import Path

from .presence import Presence

logger = logging.getLogger("anima.daemon")

DEFAULT_PORT = 8077
DEFAULT_DECAY_MIN = 15
DEFAULT_SNAPSHOT_MIN = 5
POLL_TICK = 2.0            # directory poller tick (seconds)
POLL_DEBOUNCE_TOLERANCE = 1.0   # min mtime delta to count as a change
WEBHOOK_DEBOUNCE = 1.5     # per-message-id re-delivery window
DIGEST_EVERY = 4           # maintenance passes between digest lines


class SingleInstanceError(RuntimeError):
    """Another daemon instance holds the lock."""


class AnimaDaemon:
    """The resident pulse. Construct, then run()."""

    def __init__(self, db_path: str | Path, port: int | None = None,
                 watch_dirs: list[str] | None = None):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.port = int(port or os.environ.get(
            "ANIMA_DAEMON_PORT", DEFAULT_PORT))
        watch_env = os.environ.get("ANIMA_WATCH_DIRS", "")
        env_dirs = [d.strip() for d in watch_env.split(",") if d.strip()]
        self.watch_dirs = [Path(d) for d in (watch_dirs or env_dirs)]
        self.presence = None
        self._stop = threading.Event()
        self._lock_fd = None
        self._seen_files: dict[str, float] = {}   # path -> last mtime
        self._seen_msgs: dict[str, float] = {}    # webhook debounce
        self._stats = {"events_observed": 0, "webhook_posts": 0,
                       "bot_skipped": 0, "file_changes": 0,
                       "maintenance_passes": 0}

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def _acquire_lock(self) -> None:
        lock_path = self.db_path.parent / "anima-daemon.lock"
        self._lock_fd = open(lock_path, "w")
        try:
            fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SingleInstanceError(
                f"another anima daemon already holds {lock_path} — "
                f"exiting 3 (duplicate, not healthy)")

    def _handle_signal(self, signum, frame):
        logger.info("daemon: signal %s — graceful shutdown", signum)
        self._stop.set()

    def run(self) -> int:
        self._acquire_lock()
        try:
            return self._run_inner()
        finally:
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            except Exception:
                pass
            self._lock_fd.close()

    def _run_inner(self) -> int:
        from .presence import Presence
        self.presence = Presence(db_path=self.db_path)
        try:
            signal.signal(signal.SIGTERM, self._handle_signal)
            signal.signal(signal.SIGINT, self._handle_signal)
        except ValueError:
            # Not the main thread (e.g. driven from a test) — the stop
            # event still works; only OS-signal delivery is unavailable.
            logger.info("daemon: not main thread — OS signals off")
        logger.info("anima daemon: db=%s port=%s watch=%s",
                    self.db_path, self.port,
                    [str(d) for d in self.watch_dirs] or "none")

        poller = None
        if self.watch_dirs:
            poller = threading.Thread(target=self._poll_loop,
                                      daemon=True, name="dir-poller")
            poller.start()

        srv = self._make_server()
        srv.setblocking(False)
        sel = selectors.DefaultSelector()
        sel.register(srv, selectors.EVENT_READ)

        decay_every = int(os.environ.get(
            "ANIMA_DECAY_MIN", DEFAULT_DECAY_MIN)) * 60
        snap_every = int(os.environ.get(
            "ANIMA_SNAPSHOT_MIN", DEFAULT_SNAPSHOT_MIN)) * 60
        last_decay = last_snap = time.monotonic()
        pass_count = 0

        try:
            while not self._stop.is_set():
                # sensory: accept + serve one event batch (0.5s tick)
                for key, _mask in sel.select(timeout=0.5):
                    try:
                        conn, _addr = srv.accept()
                    except OSError:
                        continue
                    with conn:
                        conn.setblocking(True)
                        self._handle_connection(conn)
                # maintenance: internal timer, never user-configured
                now = time.monotonic()
                if now - last_decay >= decay_every:
                    self._maintenance("decay")
                    last_decay = now
                if now - last_snap >= snap_every:
                    self._maintenance("snapshot")
                    last_snap = now
                    pass_count += 1
                    if pass_count % DIGEST_EVERY == 0:
                        self._digest()
        finally:
            # graceful shutdown: final snapshot, honest exit
            try:
                if self.presence is not None:
                    self.presence.write_snapshot(
                        self.db_path.parent / "snapshot.md")
                logger.info("anima daemon: final snapshot written")
            except Exception as exc:  # noqa: BLE001
                logger.warning("daemon: final snapshot failed: %s", exc)
            sel.close()
            srv.close()
        return 0

    # ------------------------------------------------------------------ #
    # Sensory loop — webhook receiver
    # ------------------------------------------------------------------ #

    def _make_server(self) -> socket.socket:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", self.port))
        srv.listen(16)
        return srv

    def _handle_connection(self, conn: socket.socket) -> None:
        """One HTTP exchange. Fail-open: a bad request never kills the
        pulse — the error is logged and the connection closed."""
        try:
            conn.settimeout(5)
            data = b""
            while b"\r\n\r\n" not in data:
                chunk = conn.recv(65536)
                if not chunk:
                    return
                data += chunk
            head, _, body = data.partition(b"\r\n\r\n")
            lines = head.decode("latin-1").split("\r\n")
            method, path, _ = lines[0].split(" ", 2)
            clen = 0
            for line in lines[1:]:
                if line.lower().startswith("content-length:"):
                    clen = int(line.split(":", 1)[1].strip())
            while len(body) < clen:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                body += chunk

            if path.startswith("/health"):
                self._respond(conn, 200, '{"status": "ok"}')
                return
            if method == "POST" and path.startswith("/webhook"):
                self._handle_webhook(conn, body)
                return
            self._respond(conn, 404, '{"error": "not found"}')
        except Exception as exc:  # noqa: BLE001 — one bad event never kills the pulse
            logger.warning("daemon: connection error: %s", exc)
            try:
                self._respond(conn, 500, '{"error": "internal"}')
            except Exception:
                pass

    def _handle_webhook(self, conn: socket.socket, body: bytes) -> None:
        try:
            payload = json.loads(body.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._respond(conn, 400, '{"error": "bad json"}')
            return
        author = payload.get("author") or {}
        msg_id = str(payload.get("id") or "")
        if author.get("bot"):
            self._stats["bot_skipped"] += 1
            self._respond(conn, 204, "", extra_headers={
                "X-Skip-Reason": "bot"})
            return
        # Debounce rapid re-deliveries of the same message id (1.5s
        # window, matching the private watcher's contract).
        now = time.monotonic()
        if msg_id:
            last = self._seen_msgs.get(msg_id)
            if last is not None and now - last < WEBHOOK_DEBOUNCE:
                self._respond(conn, 204, "", extra_headers={
                    "X-Skip-Reason": "debounce"})
                return
            self._seen_msgs[msg_id] = now
            if len(self._seen_msgs) > 4096:  # bound the debounce map
                cutoff = now - 60
                self._seen_msgs = {k: v for k, v in self._seen_msgs.items()
                                   if v > cutoff}
        self.presence.record_event(
            source="discord", kind="conversation", payload=payload)
        self._stats["events_observed"] += 1
        self._stats["webhook_posts"] += 1
        self._respond(conn, 200, '{"ok": true}')

    def _respond(self, conn: socket.socket, code: int, body: str,
                 extra_headers: dict | None = None) -> None:
        reason = {200: "OK", 204: "No Content", 400: "Bad Request",
                  404: "Not Found", 500: "Internal"}.get(code, "OK")
        headers = [f"HTTP/1.1 {code} {reason}",
                   f"Content-Length: {len(body)}",
                   "Connection: close"]
        for k, v in (extra_headers or {}).items():
            headers.append(f"{k}: {v}")
        raw = ("\r\n".join(headers) + "\r\n\r\n").encode() + body.encode()
        try:
            conn.sendall(raw)
        except OSError:
            pass

    # ------------------------------------------------------------------ #
    # Sensory loop — directory poller (debounced pull)
    # ------------------------------------------------------------------ #

    def _poll_loop(self) -> None:
        while not self._stop.is_set():
            try:
                for d in self.watch_dirs:
                    if not d.exists():
                        continue
                    for f in d.iterdir():
                        if not f.name.endswith(".jsonl"):
                            continue
                        if f.name.endswith(".trajectory.jsonl"):
                            continue
                        try:
                            mtime = f.stat().st_mtime
                        except OSError:
                            continue
                        key = str(f)
                        last = self._seen_files.get(key)
                        if last is None:
                            self._seen_files[key] = mtime
                            continue
                        if mtime - last >= POLL_DEBOUNCE_TOLERANCE:
                            self._seen_files[key] = mtime
                            self._on_file_change(f)
            except Exception as exc:  # noqa: BLE001 — the poller never dies
                logger.warning("daemon: poller error: %s", exc)
            if self._stop.wait(POLL_TICK):
                return

    def _on_file_change(self, path: Path) -> None:
        """A watched transcript changed — observe it. The public daemon
        records the event; transcript extraction/judgment is the
        deployment's own layer (the private house runs its processor
        outside this process)."""
        try:
            self.presence.record_event(
                source="file", kind="session_activity",
                payload={"path": str(path), "mtime": path.stat().st_mtime})
            self._stats["file_changes"] += 1
        except Exception as exc:  # noqa: BLE001
            logger.warning("daemon: file event failed: %s", exc)

    # ------------------------------------------------------------------ #
    # Maintenance cycle
    # ------------------------------------------------------------------ #

    def _maintenance(self, kind: str) -> None:
        """One maintenance pass. Never fatal: a failed pass logs loudly
        and the pulse continues (the next pass retries)."""
        try:
            if self.presence is None:
                return
            if kind == "decay":
                self.presence.decay_pass()
            else:
                self.presence.write_snapshot(
                    self.db_path.parent / "snapshot.md")
            self._stats["maintenance_passes"] += 1
        except Exception as exc:  # noqa: BLE001 — loud, never fatal
            logger.error("daemon: maintenance pass (%s) failed: %s",
                         kind, exc)

    def _digest(self) -> None:
        try:
            with self.presence.store._conn() as conn:
                pending = conn.execute(
                    "SELECT COUNT(*) FROM intake_candidates "
                    "WHERE status='pending'").fetchone()[0]
                items = conn.execute(
                    "SELECT COUNT(*) FROM attention_items "
                    "WHERE status='active'").fetchone()[0]
            logger.info(
                "daemon digest: events=%d files=%d posts=%d botskip=%d "
                "queue=%d board=%d",
                self._stats["events_observed"], self._stats["file_changes"],
                self._stats["webhook_posts"], self._stats["bot_skipped"],
                pending, items)
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ #
    # Test seams
    # ------------------------------------------------------------------ #

    def stats(self) -> dict:
        return dict(self._stats)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    db = os.environ.get("ANIMA_DB", "./data/presence.db")
    daemon = AnimaDaemon(db_path=db)
    try:
        return daemon.run()
    except SingleInstanceError as exc:
        print(f"anima daemon: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())