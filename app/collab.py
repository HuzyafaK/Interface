"""Several instances of this assistant, sharing one workspace safely.

The chat window and the coding window are different instances of the same
system. They already share memory, because memory is one SQLite file. What they
do not share by default is *awareness*, and that gap has a specific, classic
failure:

    instance A reads report.md
    instance B rewrites report.md
    instance A writes back the version it read, silently erasing B's work

This is the lost update, and no amount of model quality prevents it — A's write
is perfectly reasonable given what A knows. It is a coordination problem, so it
gets a coordination answer: every read records the version it saw, every write
checks whether that version is still current, and a stale write is refused and
handed back as a tool error explaining exactly what changed.

Deterministic, in code, at the moment of the write. Not a prompt asking the model
to be careful.

Multi-person is deliberately out of scope. This is one person at one machine
with several windows open, which is the case that exists today; several people
would change the trust model — the confirmation gate, the workspace boundary and
the memory store all assume a single owner — and that deserves its own design.
"""
from __future__ import annotations

import os
import time
import uuid
from contextvars import ContextVar

from . import store

# This process, as seen by the others.
INSTANCE_ID = f"{os.getpid()}-{uuid.uuid4().hex[:6]}"
INSTANCE_KIND = os.environ.get("ASSISTANT_INSTANCE_KIND", "chat")

# An instance is considered gone if it has not checked in for this long.
STALE_AFTER_SECONDS = 90

# Which session is executing right now, so a read can be attributed to it.
current_session: ContextVar[str | None] = ContextVar("current_session", default=None)


def heartbeat() -> None:
    store.record_instance(INSTANCE_ID, INSTANCE_KIND, time.time())


def peers() -> list[dict]:
    """Other live instances, most recently seen first."""
    now = time.time()
    return [
        {**row, "seconds_ago": round(now - row["last_seen"], 1)}
        for row in store.list_instances()
        if row["id"] != INSTANCE_ID and now - row["last_seen"] < STALE_AFTER_SECONDS
    ]


# ------------------------------------------------------------ observations

def observed(path: str, version: float) -> None:
    """Record that the current session has seen this version of a file."""
    session = current_session.get()
    if session:
        store.record_observation(session, path, version)


def changed_since_read(path: str, current_version: float) -> dict | None:
    """Did somebody else change this file since this session last read it?"""
    session = current_session.get()
    if not session:
        return None
    seen = store.last_observation(session, path)
    if seen is None:
        return None  # never read here: this is a blind write, not a stale one
    if abs(seen["version"] - current_version) < 1e-6:
        return None
    writer = store.last_writer(path)
    return {
        "path": path,
        "version_seen": seen["version"],
        "version_now": current_version,
        "changed_by": (writer or {}).get("instance_id"),
        "changed_by_me": bool(writer and writer["instance_id"] == INSTANCE_ID),
        "when": (writer or {}).get("ts"),
    }


def record_write(path: str) -> None:
    store.record_workspace_event(INSTANCE_ID, "write", path, time.time())


def recent_activity(limit: int = 20) -> list[dict]:
    events = store.recent_workspace_events(limit)
    for event in events:
        event["mine"] = event["instance_id"] == INSTANCE_ID
    return events
