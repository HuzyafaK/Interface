"""Reaching the live session from inside a tool, without a circular import.

`harness` imports the tool registry, so a tool cannot import `harness`. The two
things that genuinely need the session -- the web tools, which decide whether
this conversation is online and mark it tainted -- go through here instead.

Deliberately tiny, and deliberately not a general back door: everything else a
tool needs arrives in its arguments.
"""
from __future__ import annotations


def current(session_id: str | None):
    from . import harness

    if not session_id:
        return None
    return harness.SESSIONS.get(session_id)
