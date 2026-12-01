"""DM session exclusion utility — privacy filter for Michael/Peaches DMs.

The DM session key is 'agent:main:main'. Session keys → session IDs are
mapped in ~/.openclaw/agents/main/sessions/sessions.json.

This module resolves which session IDs are DM sessions and provides
helpers to check if a file path or session ID belongs to a DM session.

All functions cache results and reload only when sessions.json mtime
changes.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional, Set

# Path to the sessions registry.
_SESSIONS_JSON = Path(os.environ.get("ANIMA_SESSIONS_JSON",
    str(Path.home() / ".anima" / "sessions" / "sessions.json")))

# Session keys that represent DM sessions between Michael and Peaches.
_DM_KEY_PREFIX = "agent:main:main"

# Cache: (mtime, session_ids, path_patterns)
_cache: Optional[tuple[float, Set[str], Set[str]]] = None


def _load_sessions_json(path: Path = _SESSIONS_JSON) -> dict:
    """Load and parse sessions.json. Returns {} on any error."""
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _resolve_dm_sessions(path: Path = _SESSIONS_JSON) -> tuple[Set[str], Set[str]]:
    """Resolve DM session IDs and path patterns from sessions.json.

    Returns:
        (session_ids, path_patterns) where:
          - session_ids: set of UUID strings for DM sessions
          - path_patterns: set of substrings like 'sessions/main/<uuid>.jsonl'
    """
    sessions = _load_sessions_json(path)
    session_ids: Set[str] = set()
    path_patterns: Set[str] = set()

    for key, val in sessions.items():
        if not isinstance(val, dict):
            continue
        if not key.startswith(_DM_KEY_PREFIX):
            continue
        sid = val.get("sessionId", "")
        if not sid:
            continue
        session_ids.add(sid)
        # FTS path format: sessions/main/<uuid>.jsonl
        path_patterns.add(f"sessions/main/{sid}.jsonl")
        # Also add the bare UUID for substring matching on file paths.
        path_patterns.add(sid)

    return session_ids, path_patterns


def get_dm_excluded_sessions(path: Optional[Path] = None) -> tuple[Set[str], Set[str]]:
    """Get the set of DM session IDs and path patterns.

    Caches results and reloads only if sessions.json mtime changed.
    NOTE: `path` is resolved at CALL time (module attribute _SESSIONS_JSON)
    so tests can patch it deterministically.

    Returns:
        (session_ids, path_patterns)
    """
    global _cache

    if path is None:
        path = _SESSIONS_JSON

    try:
        mtime = path.stat().st_mtime
    except OSError:
        # File doesn't exist — return empty sets.
        _cache = (0.0, set(), set())
        return set(), set()

    if _cache is not None and _cache[0] == mtime:
        return _cache[1], _cache[2]

    session_ids, path_patterns = _resolve_dm_sessions(path)
    _cache = (mtime, session_ids, path_patterns)
    return session_ids, path_patterns


def is_dm_session_id(session_id: str, path: Optional[Path] = None) -> bool:
    """Check if a session ID belongs to a DM session."""
    if not session_id:
        return False
    session_ids, _ = get_dm_excluded_sessions(path)
    return session_id in session_ids


def is_dm_file(file_path: str | Path, path: Optional[Path] = None) -> bool:
    """Check if a file path belongs to a DM session.

    Matches on:
      - The session UUID appearing in the path
      - The 'sessions/main/<uuid>.jsonl' pattern

    NOTE: `path` is resolved at CALL time so tests can patch
    dm_exclusion._SESSIONS_JSON deterministically.
    """
    if not file_path:
        return False
    fp = str(file_path)
    _, path_patterns = get_dm_excluded_sessions(path)
    return any(pattern in fp for pattern in path_patterns)


def _clear_cache() -> None:
    """Clear the cache. Used in tests."""
    global _cache
    _cache = None
