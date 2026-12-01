"""Interaction signals — filesystem-based Discord/text activity detection.

`Presence._time_since_last_interaction()` needs to know when the principal
and agent last interacted over text — their primary channel. The events
table holds no reliable text-interaction events (watchers never record
DM activity), but the session host appends to the transcript file on
every message, so session-file mtimes are ground truth for live contact.

Signals considered (session keys from sessions.json):
  - `agent:main:main*`                            — the primary DM session
  - `agent:main:discord:default:direct:*`         — Discord 1:1 DM channels

Guild channel sessions (`agent:main:discord:channel:*`) are deliberately
EXCLUDED: they are dominated by automated posts (Anima Report, Action
Loop), which would make "last interaction" effectively constant and
permanently defeat the no-contact concern mechanic. Cron/subagent/
harness sessions are excluded for the same reason.

All functions cache on sessions.json mtime (same pattern as
dm_exclusion.py) and take injectable paths so tests run hermetically.
"""

from __future__ import annotations

import os

from pathlib import Path
from typing import Optional

# Reuse the error-tolerant sessions.json loader from dm_exclusion
# (no import cycle — dm_exclusion has no src/ dependencies).
from dm_exclusion import _load_sessions_json

# Path to the sessions registry (module constant so tests patch it).
_SESSIONS_JSON = (
    Path(os.environ.get(
        "ANIMA_SESSIONS_JSON",
        str(Path.home() / ".anima" / "sessions" / "sessions.json")))
)
_SESSIONS_DIR = _SESSIONS_JSON.parent

# Session-key prefixes that represent direct text interaction with the principal.
_TEXT_KEY_PREFIXES = (
    "agent:main:main",
    "agent:main:discord:default:direct:",
)

# Cache: (sessions_json_mtime, ts_or_None)
_cache: Optional[tuple[float, Optional[float]]] = None


def _latest_ts(
    sessions: dict, sessions_dir: Path
) -> Optional[float]:
    """Max activity timestamp across text sessions, or None."""
    stamps: list[float] = []
    for key, val in sessions.items():
        if not isinstance(val, dict):
            continue
        if not key.startswith(_TEXT_KEY_PREFIXES):
            continue
        # 1. Transcript file mtime — ground truth for live conversation.
        rel = val.get("sessionFile") or ""
        f = (sessions_dir / rel) if rel else None
        if f is None:
            sid = val.get("sessionId", "")
            f = sessions_dir / f"{sid}.jsonl" if sid else None
        try:
            if f is not None and f.exists():
                stamps.append(f.stat().st_mtime)
                continue
        except OSError:
            pass
        # 2. Fallback: registry's updatedAt (epoch ms) when the file
        #    is missing/rotated.
        upd = val.get("updatedAt")
        try:
            if upd is not None:
                stamps.append(float(upd) / 1000.0)
        except (TypeError, ValueError):
            continue
    return max(stamps) if stamps else None


def last_text_activity_ts(
    path: Optional[Path] = None,
    sessions_dir: Optional[Path] = None,
) -> Optional[float]:
    """Return the unix timestamp of the most recent DM/text session
    activity with the principal, or None when no text sessions are known.

    Caches on sessions.json mtime; `path`/`sessions_dir` are resolved at
    CALL time so tests can patch the module constants deterministically.
    """
    global _cache

    if path is None:
        path = _SESSIONS_JSON
    if sessions_dir is None:
        sessions_dir = _SESSIONS_DIR

    try:
        mtime = path.stat().st_mtime
    except OSError:
        # Registry missing — no signal rather than a stale guess.
        _cache = (0.0, None)
        return None

    if _cache is not None and _cache[0] == mtime and path == _SESSIONS_JSON:
        return _cache[1]

    sessions = _load_sessions_json(path)
    ts = _latest_ts(sessions, sessions_dir)

    # Only cache the default-location result; injected test paths change
    # per-call and must not poison the production cache.
    if path == _SESSIONS_JSON:
        _cache = (mtime, ts)
    return ts


def _clear_cache() -> None:
    """Clear the cache. Used in tests."""
    global _cache
    _cache = None
