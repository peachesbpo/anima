#!/usr/bin/env python3
"""
anima-discord-webhook — Discord message ingress for the Ambient Awareness Layer.

A lightweight HTTP listener (stdlib only — no Flask/FastAPI/requests) that
receives Discord message payloads and pushes them into the presence store
via Presence().record_event(). Binds to 127.0.0.1:8077.

Endpoints:
    POST /webhook   — JSON payload: {content, author:{id,username,bot},
                                     channel:{id,name}, timestamp, id}
                      Bot messages are skipped (X-Skip-Reason header set,
                      204 No Content). Valid messages are recorded as
                      source='discord', kind='conversation'.
    GET  /health    — returns {"status": "ok"}

Writes JSONL observability log to data/discord-webhook.log. Debounces
rapid re-deliveries of the same message id (1.5s window, matching
file_watcher).

WAL mode on presence.db makes concurrent writes with the heartbeat / TUI /
file_watcher safe.

Run:
    python3 watchers/discord_webhook.py
    python3 watchers/discord_webhook.py --port 8078   # override port
    python3 watchers/discord_webhook.py --once         # health self-check, no daemon

systemd unit: anima-discord-webhook.service

Install (systemd user unit):
    mkdir -p ~/.config/systemd/user
    cp watchers/anima-discord-webhook.service ~/.config/systemd/user/
    systemctl --user daemon-reload
    systemctl --user enable --now anima-discord-webhook.service
    # view logs:
    journalctl --user -u anima-discord-webhook.service -f
    # also tail the JSONL log:
    tail -f data/discord-webhook.log
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Make src importable.
HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from anima.presence import Presence  # noqa: E402

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

HOST = "127.0.0.1"
PORT = 8077
DB_PATH = HERE.parent / "data" / "presence.db"
LOG_PATH = HERE.parent / "data" / "discord-webhook.log"

DEBOUNCE_SECONDS = 1.5  # collapse rapid re-deliveries of the same message id

# --------------------------------------------------------------------------- #
# Server
# --------------------------------------------------------------------------- #

class DiscordWebhookServer:
    def __init__(
        self,
        host: str = HOST,
        port: int = PORT,
        db_path: Path | None = None,
        log_path: Path | None = None,
    ):
        self.host = host
        self.port = port
        self.p = Presence(db_path) if db_path else Presence()
        self._log_path = log_path if log_path is not None else LOG_PATH
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fp = self._log_path.open("a", encoding="utf-8")

        self._debounce: dict[str, float] = {}  # message_id -> last-seen time
        self._debounce_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._server: ThreadingHTTPServer | None = None
        self._serve_thread: threading.Thread | None = None

        # Build the handler with a closure over this server instance so the
        # BaseHTTPRequestHandler can reach the watcher methods.
        watcher = self

        class Handler(BaseHTTPRequestHandler):
            # Quiet logging — we keep our own JSONL log.
            def log_message(self, fmt, *args):  # noqa: A003
                pass

            def _send_json(self, status: int, obj: dict, extra_headers=None):
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def _send_empty(self, status: int, extra_headers=None):
                self.send_response(status)
                self.send_header("Content-Length", "0")
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()

            def do_GET(self):  # noqa: N802
                if self.path == "/health":
                    watcher._log("health check")
                    self._send_json(200, {"status": "ok"})
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self):  # noqa: N802
                if self.path != "/webhook":
                    self._send_json(404, {"error": "not found"})
                    return

                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b""
                try:
                    payload = json.loads(raw.decode("utf-8")) if raw else {}
                except (json.JSONDecodeError, UnicodeDecodeError) as ex:
                    watcher._log("invalid JSON payload", error=str(ex))
                    self._send_json(400, {"error": "invalid json"})
                    return

                # Validate minimal shape.
                author = payload.get("author") or {}
                channel = payload.get("channel") or {}
                message_id = payload.get("id")

                # Bot filter: skip author.bot == true.
                if author.get("bot") is True:
                    watcher._log("skipped bot message",
                                 message_id=message_id,
                                 author=author.get("username"))
                    self._send_empty(
                        204,
                        extra_headers={"X-Skip-Reason": "bot message"},
                    )
                    return

                # Debounce on message id (collapse rapid re-deliveries).
                if message_id is not None and not watcher._debounced(message_id):
                    watcher._log("debounced duplicate",
                                 message_id=message_id)
                    self._send_empty(
                        204,
                        extra_headers={"X-Skip-Reason": "debounced"},
                    )
                    return

                event_payload = {
                    "author_id": author.get("id"),
                    "author_name": author.get("username"),
                    "channel_id": channel.get("id"),
                    "channel_name": channel.get("name"),
                    "content": payload.get("content"),
                    "timestamp": payload.get("timestamp"),
                    "message_id": message_id,
                }

                try:
                    eid = watcher.p.record_event(
                        source="discord",
                        kind="conversation",
                        payload=event_payload,
                    )
                    watcher._log("recorded discord event",
                                 event_id=eid,
                                 message_id=message_id,
                                 channel=channel.get("name"),
                                 author=author.get("username"))
                except Exception as ex:  # noqa: BLE001
                    watcher._log("record_event FAILED",
                                 error=str(ex), message_id=message_id)
                    self._send_json(500, {"error": "record failed"})
                    return

                self._send_empty(204)

        self._handler_cls = Handler

        # Install signal handlers (only in main thread; safe when run as daemon).
        try:
            signal.signal(signal.SIGTERM, self._handle_signal)
            signal.signal(signal.SIGINT, self._handle_signal)
        except (ValueError, OSError):
            # Not in main thread (e.g. under tests) — skip.
            pass

    # ------------------------------------------------------------------ #
    # Logging / debounce / recording
    # ------------------------------------------------------------------ #

    def _log(self, msg: str, **fields):
        entry = {"ts": _now_iso(), "msg": msg, **fields}
        line = json.dumps(entry, ensure_ascii=False)
        self._log_fp.write(line + "\n")
        self._log_fp.flush()
        print(line, flush=True)

    def _close_log(self, final_msg: str | None = None) -> None:
        """Close the log file handle and optionally append a final marker."""
        try:
            self._log_fp.close()
        except Exception:  # noqa: BLE001
            pass
        if final_msg:
            try:
                with self._log_path.open("a", encoding="utf-8") as fp:
                    fp.write(json.dumps(
                        {"ts": _now_iso(), "msg": final_msg},
                        ensure_ascii=False) + "\n")
            except Exception:  # noqa: BLE001
                pass

    def _debounced(self, key: str) -> bool:
        """Return True if this key should be processed (past debounce window).
        Otherwise record the time and skip. Mirrors file_watcher logic."""
        now = time.time()
        with self._debounce_lock:
            last = self._debounce.get(key, 0)
            if now - last < DEBOUNCE_SECONDS:
                self._debounce[key] = now
                return False
            self._debounce[key] = now
            return True

    # ------------------------------------------------------------------ #
    # Signal handling
    # ------------------------------------------------------------------ #

    def _handle_signal(self, signum, frame):
        self._log(f"received signal {signum}, shutting down")
        self.stop()

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def start(self) -> None:
        self._server = ThreadingHTTPServer((self.host, self.port),
                                           self._handler_cls)
        self._server.daemon_threads = True
        self._log("anima-discord-webhook starting",
                  host=self.host, port=self.port,
                  db=str(self.p.db_path))
        self._serve_thread = threading.Thread(
            target=self._server.serve_forever,
            name="discord-webhook-serve",
            daemon=True,
        )
        self._serve_thread.start()
        self._log("listening", host=self.host, port=self.port)

        # Block until asked to stop. Signals interrupt this wait.
        try:
            while not self._stop_event.is_set():
                self._stop_event.wait(timeout=1.0)
        finally:
            self._close_log("anima-discord-webhook stopped")

    def stop(self) -> None:
        """Idempotent shutdown request. Safe to call from any thread.

        Stops the serve_forever loop, closes the listening socket, and joins
        the serve thread. Sets the stop event so any blocking start() loop
        also exits."""
        self._stop_event.set()
        srv = self._server
        if srv is not None:
            try:
                srv.shutdown()  # unblocks serve_forever
            except Exception:  # noqa: BLE001
                pass
            try:
                srv.server_close()  # release the listening socket
            except Exception:  # noqa: BLE001
                pass
            if self._serve_thread is not None and self._serve_thread.is_alive():
                self._serve_thread.join(timeout=5.0)
            self._server = None

    # ------------------------------------------------------------------ #
    # Test/debug helpers
    # ------------------------------------------------------------------ #

    def start_background(self) -> None:
        """Start serving in a background thread without blocking. For tests."""
        self._server = ThreadingHTTPServer((self.host, self.port),
                                           self._handler_cls)
        self._server.daemon_threads = True
        self._serve_thread = threading.Thread(
            target=self._server.serve_forever,
            name="discord-webhook-serve",
            daemon=True,
        )
        self._serve_thread.start()

    def health_selfcheck(self) -> int:
        """Hit our own /health endpoint and return 0 on success, 1 on failure."""
        import urllib.request
        url = f"http://{self.host}:{self.port}/health"
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return 0 if data.get("status") == "ok" else 1
        except Exception as ex:  # noqa: BLE001
            print(f"health selfcheck FAILED: {ex}", file=sys.stderr)
            return 1


def _now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Anima Discord webhook listener daemon"
    )
    parser.add_argument("--host", default=HOST, help="bind host")
    parser.add_argument("--port", type=int, default=PORT, help="bind port")
    parser.add_argument("--once", action="store_true",
                        help="start, hit /health, exit (debug self-check)")
    args = parser.parse_args()

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    srv = DiscordWebhookServer(host=args.host, port=args.port)

    if args.once:
        srv.start_background()
        try:
            return srv.health_selfcheck()
        finally:
            srv.stop()
            # give the serve thread a moment to wind down
            if srv._serve_thread is not None and srv._serve_thread.is_alive():
                srv._serve_thread.join(timeout=2.0)
    srv.start()
    return 0


if __name__ == "__main__":
    sys.exit(main())
