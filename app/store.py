"""Durable session state, in SQLite (stdlib, no server, one file).

Conversations survive restarts because a daily driver that forgets everything
when you close it is not a daily driver. The same file holds the turn trace,
which is what phase 5 is actually for: friction you can point at afterwards
instead of trying to recall.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from .config import STATE_DIR

DB_PATH = STATE_DIR / "assistant.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id            TEXT PRIMARY KEY,
    model         TEXT NOT NULL,
    think         INTEGER NOT NULL DEFAULT 0,
    think_cap     INTEGER NOT NULL DEFAULT 300,
    messages      TEXT NOT NULL DEFAULT '[]',
    transcript    TEXT NOT NULL DEFAULT '[]',
    pending       TEXT,
    capabilities  TEXT,
    title         TEXT,
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS traces (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    ts          REAL NOT NULL,
    kind        TEXT NOT NULL,
    payload     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS traces_session ON traces (session_id, ts);
CREATE TABLE IF NOT EXISTS profiles (
    model_id    TEXT PRIMARY KEY,
    payload     TEXT NOT NULL,
    updated_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS memories (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    kind        TEXT NOT NULL,
    subject     TEXT NOT NULL,
    fact        TEXT NOT NULL,
    source      TEXT,
    created_at  REAL NOT NULL,
    UNIQUE (kind, subject)
);
CREATE TABLE IF NOT EXISTS instances (
    id         TEXT PRIMARY KEY,
    kind       TEXT NOT NULL,
    last_seen  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS workspace_events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    instance_id  TEXT NOT NULL,
    action       TEXT NOT NULL,
    path         TEXT NOT NULL,
    ts           REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS workspace_events_path ON workspace_events (path, ts);
CREATE TABLE IF NOT EXISTS observations (
    session_id  TEXT NOT NULL,
    path        TEXT NOT NULL,
    version     REAL NOT NULL,
    ts          REAL NOT NULL,
    PRIMARY KEY (session_id, path)
);
CREATE TABLE IF NOT EXISTS watchers (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    directory   TEXT NOT NULL,
    pattern     TEXT NOT NULL,
    instruction TEXT NOT NULL,
    enabled     INTEGER NOT NULL DEFAULT 1,
    created_at  REAL NOT NULL,
    last_fired  REAL,
    runs        INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS watch_seen (
    watcher_id  TEXT NOT NULL,
    path        TEXT NOT NULL,
    size        INTEGER NOT NULL,
    mtime       REAL NOT NULL,
    PRIMARY KEY (watcher_id, path)
);
CREATE TABLE IF NOT EXISTS settings (
    key    TEXT PRIMARY KEY,
    value  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS grants (
    path        TEXT PRIMARY KEY,
    reason      TEXT NOT NULL DEFAULT '',
    mode        TEXT NOT NULL DEFAULT 'read',
    granted_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS tasks (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    goal        TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL DEFAULT 'open',
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS task_sessions (
    task_id     TEXT NOT NULL,
    session_id  TEXT NOT NULL,
    joined_at   REAL NOT NULL,
    PRIMARY KEY (task_id, session_id)
);
CREATE INDEX IF NOT EXISTS task_sessions_session ON task_sessions (session_id);
CREATE TABLE IF NOT EXISTS task_notes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id     TEXT NOT NULL,
    kind        TEXT NOT NULL,
    text        TEXT NOT NULL,
    session_id  TEXT,
    ts          REAL NOT NULL,
    settled_at  REAL
);
CREATE INDEX IF NOT EXISTS task_notes_task ON task_notes (task_id, id);
CREATE TABLE IF NOT EXISTS routines (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    at            TEXT NOT NULL,
    days          TEXT NOT NULL,
    instruction   TEXT NOT NULL,
    enabled       INTEGER NOT NULL DEFAULT 1,
    created_at    REAL NOT NULL,
    last_run_date TEXT,
    last_run_at   REAL,
    runs          INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS watch_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    watcher_id  TEXT NOT NULL,
    path        TEXT NOT NULL,
    session_id  TEXT NOT NULL,
    status      TEXT NOT NULL,
    summary     TEXT NOT NULL DEFAULT '',
    started_at  REAL NOT NULL,
    ended_at    REAL,
    seen_at     REAL
);
CREATE INDEX IF NOT EXISTS watch_runs_watcher ON watch_runs (watcher_id, id);
CREATE TABLE IF NOT EXISTS approval_queue (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      INTEGER NOT NULL,
    session_id  TEXT NOT NULL,
    tool_name   TEXT NOT NULL,
    payload     TEXT NOT NULL,
    reason      TEXT NOT NULL DEFAULT '',
    created_at  REAL NOT NULL,
    decided_at  REAL,
    decision    TEXT
);
CREATE INDEX IF NOT EXISTS approval_queue_open ON approval_queue (decided_at, id);
CREATE TABLE IF NOT EXISTS journal (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    turn        INTEGER NOT NULL,
    tool        TEXT NOT NULL,
    summary     TEXT NOT NULL,
    changes     TEXT NOT NULL,
    ts          REAL NOT NULL,
    undone_at   REAL
);
CREATE INDEX IF NOT EXISTS journal_session ON journal (session_id, id);
CREATE TABLE IF NOT EXISTS approvals (
    session_id  TEXT NOT NULL,
    tool_name   TEXT NOT NULL,
    scope       TEXT NOT NULL,
    created_at  REAL NOT NULL,
    PRIMARY KEY (session_id, tool_name, scope)
);
"""


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(_SCHEMA)
    _migrate(conn)
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """Add columns an older database will not have.

    `CREATE TABLE IF NOT EXISTS` does nothing to a table that already exists, so
    a new column has to be added explicitly or the app silently runs against the
    old shape.
    """
    additions = {
        "sessions": (("pinned", "INTEGER NOT NULL DEFAULT 0"),
                     # Permission to go online was given for this conversation
                     # and must survive closing the window, or the user is asked
                     # the same question every morning.
                     ("online", "INTEGER NOT NULL DEFAULT 0")),
        # Watchers and routines both produce runs, and the user wants one list of
        # what happened while they were away rather than two. `kind` is what tells
        # them apart in that list.
        "watch_runs": (("kind", "TEXT NOT NULL DEFAULT 'watcher'"),
                       ("late", "INTEGER NOT NULL DEFAULT 0")),
        # Which piece of work a standing rule was set up for, so that what it
        # finds comes back to that work rather than to nowhere.
        "watchers": (("task_id", "TEXT"),),
        "routines": (("task_id", "TEXT"),),
    }
    for table, columns in additions.items():
        existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        for column, spec in columns:
            if column not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {spec}")
    conn.commit()


_conn = _connect()

# `check_same_thread=False` lets any thread use this connection; it does not make
# concurrent use safe. Independent tools run in parallel threads and each records
# what it read, so every statement goes through one lock.
_lock = threading.RLock()


class _Guarded:
    """The connection, serialised. Same API, one writer at a time."""

    def __init__(self, conn):
        self._conn = conn

    def execute(self, *args, **kwargs):
        with _lock:
            return self._conn.execute(*args, **kwargs)

    def executescript(self, *args, **kwargs):
        with _lock:
            return self._conn.executescript(*args, **kwargs)

    def commit(self):
        with _lock:
            return self._conn.commit()

    def __getattr__(self, name):
        return getattr(self._conn, name)


_conn = _Guarded(_conn)


def save_session(session) -> None:
    now = time.time()
    _conn.execute(
        """INSERT INTO sessions (id, model, think, think_cap, messages, transcript,
                                 pending, capabilities, title, created_at,
                                 updated_at, online)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(id) DO UPDATE SET
             model=excluded.model, think=excluded.think, think_cap=excluded.think_cap,
             messages=excluded.messages, transcript=excluded.transcript,
             pending=excluded.pending, capabilities=excluded.capabilities,
             title=COALESCE(sessions.title, excluded.title),
             updated_at=excluded.updated_at, online=excluded.online""",
        (
            session.id,
            session.model,
            int(session.think),
            session.think_token_cap,
            json.dumps(session.messages),
            json.dumps(session.transcript),
            json.dumps(session.pending_dict()) if session.pending else None,
            json.dumps(session.capabilities) if session.capabilities else None,
            session.title(),
            now,
            now,
            int(getattr(session, "online", False)),
        ),
    )
    _conn.commit()


def load_session(session_id: str) -> dict | None:
    row = _conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    if row is None:
        return None
    return {
        "id": row["id"],
        "model": row["model"],
        "think": bool(row["think"]),
        "think_token_cap": row["think_cap"],
        "messages": json.loads(row["messages"]),
        "transcript": json.loads(row["transcript"]),
        "pending": json.loads(row["pending"]) if row["pending"] else None,
        "capabilities": json.loads(row["capabilities"]) if row["capabilities"] else None,
        "online": bool(row["online"]),
    }


def list_sessions(limit: int = 200) -> list[dict]:
    """Pinned first, then most recent. Empty conversations are not history.

    Watcher runs are conversations too, technically -- they have a session and a
    transcript. They are excluded here because the sidebar is a list of things
    the user said, and filling it with machine-initiated runs would bury that.
    They are reported through the digest instead, where they belong.
    """
    rows = _conn.execute(
        "SELECT id, title, model, pinned, created_at, updated_at FROM sessions "
        "WHERE transcript != '[]' AND id NOT LIKE 'watch:%' "
        "ORDER BY pinned DESC, updated_at DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def rename_session(session_id: str, title: str) -> bool:
    cur = _conn.execute("UPDATE sessions SET title = ? WHERE id = ?",
                        (title.strip()[:120], session_id))
    _conn.commit()
    return cur.rowcount > 0


def set_pinned(session_id: str, pinned: bool) -> bool:
    cur = _conn.execute("UPDATE sessions SET pinned = ? WHERE id = ?",
                        (1 if pinned else 0, session_id))
    _conn.commit()
    return cur.rowcount > 0


def delete_session(session_id: str) -> None:
    _conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
    _conn.execute("DELETE FROM traces WHERE session_id = ?", (session_id,))
    # What this conversation had seen dies with it. Left behind, a stale
    # observation would refuse writes in a session that no longer exists.
    _conn.execute("DELETE FROM observations WHERE session_id = ?", (session_id,))
    _conn.commit()


def clear_observations(session_id: str) -> None:
    _conn.execute("DELETE FROM observations WHERE session_id = ?", (session_id,))
    _conn.commit()


def trace(session_id: str, kind: str, payload: dict) -> None:
    """Append one structured event. Never raises -- tracing must not break a turn."""
    try:
        _conn.execute(
            "INSERT INTO traces (session_id, ts, kind, payload) VALUES (?,?,?,?)",
            (session_id, time.time(), kind, json.dumps(payload, default=str)[:20000]),
        )
        _conn.commit()
    except Exception:
        pass


def read_traces(session_id: str | None = None, limit: int = 200) -> list[dict]:
    if session_id:
        rows = _conn.execute(
            "SELECT * FROM traces WHERE session_id = ? ORDER BY ts DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    else:
        rows = _conn.execute(
            "SELECT * FROM traces ORDER BY ts DESC LIMIT ?", (limit,)
        ).fetchall()
    return [
        {"ts": r["ts"], "session_id": r["session_id"], "kind": r["kind"],
         "payload": json.loads(r["payload"])}
        for r in rows
    ]


def remember_approval(session_id: str, tool_name: str, scope: str) -> None:
    """Record a standing approval. Session-scoped on purpose: it expires with the
    conversation rather than becoming a permanent hole in the confirmation gate."""
    _conn.execute(
        "INSERT OR IGNORE INTO approvals VALUES (?,?,?,?)",
        (session_id, tool_name, scope, time.time()),
    )
    _conn.commit()


def has_approval(session_id: str, tool_name: str, scope: str) -> bool:
    return (
        _conn.execute(
            "SELECT 1 FROM approvals WHERE session_id=? AND tool_name=? AND scope=?",
            (session_id, tool_name, scope),
        ).fetchone()
        is not None
    )


def export_friction(path: Path) -> int:
    """Dump every recorded failure to a JSONL file -- the phase 5 friction log,
    written by the app instead of by memory."""
    rows = _conn.execute(
        "SELECT * FROM traces WHERE kind IN ('tool_error','harness_retry','ungrounded',"
        "'declined','model_error') ORDER BY ts"
    ).fetchall()
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(
                json.dumps(
                    {"ts": r["ts"], "session": r["session_id"], "kind": r["kind"],
                     "payload": json.loads(r["payload"])}
                )
                + "\n"
            )
    return len(rows)


# ------------------------------------------------------------- runtime profiles

def save_profile(model_id: str, payload: str) -> None:
    _conn.execute(
        """INSERT INTO profiles (model_id, payload, updated_at) VALUES (?,?,?)
           ON CONFLICT(model_id) DO UPDATE SET
             payload=excluded.payload, updated_at=excluded.updated_at""",
        (model_id, payload, time.time()),
    )
    _conn.commit()


def load_profile(model_id: str) -> str | None:
    row = _conn.execute("SELECT payload FROM profiles WHERE model_id = ?", (model_id,)).fetchone()
    return row["payload"] if row else None


def list_profiles() -> list[str]:
    return [r["model_id"] for r in _conn.execute("SELECT model_id FROM profiles").fetchall()]


# -------------------------------------------------------------------- memory

def remember(kind: str, subject: str, fact: str, source: str | None = None) -> None:
    """One durable fact. `subject` is the key, so a corrected fact replaces the
    old one instead of accumulating a contradictory pile."""
    _conn.execute(
        """INSERT INTO memories (kind, subject, fact, source, created_at) VALUES (?,?,?,?,?)
           ON CONFLICT(kind, subject) DO UPDATE SET
             fact=excluded.fact, source=excluded.source, created_at=excluded.created_at""",
        (kind, subject.strip().lower()[:120], fact.strip()[:600], source, time.time()),
    )
    _conn.commit()


def recall(limit: int = 40) -> list[dict]:
    rows = _conn.execute(
        "SELECT kind, subject, fact, created_at FROM memories ORDER BY created_at DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def forget(subject: str) -> int:
    cur = _conn.execute("DELETE FROM memories WHERE subject = ?", (subject.strip().lower(),))
    _conn.commit()
    return cur.rowcount


# --------------------------------------------------- multi-instance awareness

def record_instance(instance_id: str, kind: str, ts: float) -> None:
    _conn.execute(
        "INSERT INTO instances (id, kind, last_seen) VALUES (?,?,?) "
        "ON CONFLICT(id) DO UPDATE SET last_seen=excluded.last_seen",
        (instance_id, kind, ts),
    )
    _conn.commit()


def list_instances() -> list[dict]:
    return [dict(r) for r in _conn.execute(
        "SELECT id, kind, last_seen FROM instances ORDER BY last_seen DESC")]


def record_workspace_event(instance_id: str, action: str, path: str, ts: float) -> None:
    _conn.execute(
        "INSERT INTO workspace_events (instance_id, action, path, ts) VALUES (?,?,?,?)",
        (instance_id, action, path, ts),
    )
    _conn.commit()


def recent_workspace_events(limit: int = 20) -> list[dict]:
    return [dict(r) for r in _conn.execute(
        "SELECT instance_id, action, path, ts FROM workspace_events "
        "ORDER BY ts DESC LIMIT ?", (limit,))]


def last_writer(path: str) -> dict | None:
    row = _conn.execute(
        "SELECT instance_id, ts FROM workspace_events WHERE path = ? "
        "ORDER BY ts DESC LIMIT 1", (path,)).fetchone()
    return dict(row) if row else None


def record_observation(session_id: str, path: str, version: float) -> None:
    _conn.execute(
        "INSERT INTO observations (session_id, path, version, ts) VALUES (?,?,?,?) "
        "ON CONFLICT(session_id, path) DO UPDATE SET "
        "version=excluded.version, ts=excluded.ts",
        (session_id, path, version, time.time()),
    )
    _conn.commit()


def last_observation(session_id: str, path: str) -> dict | None:
    row = _conn.execute(
        "SELECT version, ts FROM observations WHERE session_id = ? AND path = ?",
        (session_id, path)).fetchone()
    return dict(row) if row else None


# --------------------------------------------------------------- the journal
#
# One row per tool call that actually moved something on disk. Rows are grouped
# by turn, because "undo that" means the whole thing the assistant just did, not
# the fourth of six file writes inside it.

def record_changes(session_id: str, turn: int, tool: str,
                   summary: str, changes: list[dict]) -> int:
    cur = _conn.execute(
        "INSERT INTO journal (session_id, turn, tool, summary, changes, ts) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (session_id, turn, tool, summary, json.dumps(changes), time.time()),
    )
    _conn.commit()
    return int(cur.lastrowid)


def list_changes(session_id: str | None = None, limit: int = 50,
                 include_undone: bool = False) -> list[dict]:
    sql = "SELECT * FROM journal"
    where, params = [], []
    if session_id:
        where.append("session_id = ?")
        params.append(session_id)
    if not include_undone:
        where.append("undone_at IS NULL")
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    return [
        {**dict(r), "changes": json.loads(r["changes"])}
        for r in _conn.execute(sql, params)
    ]


def entries_for_turn(session_id: str, turn: int) -> list[dict]:
    rows = _conn.execute(
        "SELECT * FROM journal WHERE session_id = ? AND turn = ? AND undone_at IS NULL "
        "ORDER BY id DESC",
        (session_id, turn),
    )
    return [{**dict(r), "changes": json.loads(r["changes"])} for r in rows]


def last_undoable(session_id: str) -> dict | None:
    """The most recent turn in this session that still has something to undo."""
    row = _conn.execute(
        "SELECT session_id, turn FROM journal WHERE session_id = ? AND undone_at IS NULL "
        "ORDER BY id DESC LIMIT 1",
        (session_id,),
    ).fetchone()
    if row is None:
        return None
    entries = entries_for_turn(session_id, row["turn"])
    changes = [c for e in entries for c in e["changes"]]
    return {"turn": row["turn"], "entries": [e["id"] for e in entries], "changes": changes}


def mark_undone(entry_ids: list[int]) -> None:
    if not entry_ids:
        return
    marks = ",".join("?" for _ in entry_ids)
    _conn.execute(f"UPDATE journal SET undone_at = ? WHERE id IN ({marks})",
                  [time.time(), *entry_ids])
    _conn.commit()


def highest_turn(session_id: str) -> int:
    """The largest turn number this session ever journalled, undone or not."""
    row = _conn.execute(
        "SELECT MAX(turn) AS n FROM journal WHERE session_id = ?", (session_id,)
    ).fetchone()
    return int(row["n"] or 0)


def mark_redone(entry_ids: list[int]) -> None:
    """Undo an undo. The entry becomes live again, and undoable again."""
    if not entry_ids:
        return
    marks = ",".join("?" for _ in entry_ids)
    _conn.execute(f"UPDATE journal SET undone_at = NULL WHERE id IN ({marks})",
                  entry_ids)
    _conn.commit()


def last_undone(session_id: str) -> dict | None:
    """The most recent turn that was undone and could be put back."""
    row = _conn.execute(
        "SELECT turn FROM journal WHERE session_id = ? AND undone_at IS NOT NULL "
        "ORDER BY undone_at DESC, id DESC LIMIT 1",
        (session_id,),
    ).fetchone()
    if row is None:
        return None
    rows = _conn.execute(
        "SELECT * FROM journal WHERE session_id = ? AND turn = ? AND undone_at IS NOT NULL "
        "ORDER BY id",
        (session_id, row["turn"]),
    )
    entries = [{**dict(r), "changes": json.loads(r["changes"])} for r in rows]
    return {
        "turn": row["turn"],
        "entries": [e["id"] for e in entries],
        "changes": [c for e in entries for c in e["changes"]],
    }


def undone_entry(entry_id: int) -> dict | None:
    row = _conn.execute(
        "SELECT * FROM journal WHERE id = ? AND undone_at IS NOT NULL", (entry_id,)
    ).fetchone()
    return {**dict(row), "changes": json.loads(row["changes"])} if row else None


def forget_changes_before(cutoff: float) -> int:
    """Drop journal rows older than `cutoff`. Returns how many went."""
    cur = _conn.execute("DELETE FROM journal WHERE ts < ?", (cutoff,))
    _conn.commit()
    return int(cur.rowcount or 0)


# ---------------------------------------------------------------- watchers
#
# A watcher is a standing rule, which is why it is stored rather than held in
# memory: something that acts on your files while you are not looking has to
# survive a restart visibly, and be listable, and be switchable off.

def save_watcher(watcher: dict) -> None:
    watcher.setdefault("task_id", None)
    _conn.execute(
        """INSERT INTO watchers (id, name, directory, pattern, instruction,
                                 enabled, created_at, task_id)
           VALUES (:id, :name, :directory, :pattern, :instruction, :enabled,
                   :created_at, :task_id)
           ON CONFLICT(id) DO UPDATE SET
             name = excluded.name, directory = excluded.directory,
             pattern = excluded.pattern, instruction = excluded.instruction,
             enabled = excluded.enabled""",
        watcher,
    )
    _conn.commit()


def list_watchers(only_enabled: bool = False) -> list[dict]:
    sql = "SELECT * FROM watchers"
    if only_enabled:
        sql += " WHERE enabled = 1"
    return [dict(r) for r in _conn.execute(sql + " ORDER BY created_at")]


def get_watcher(watcher_id: str) -> dict | None:
    row = _conn.execute("SELECT * FROM watchers WHERE id = ?", (watcher_id,)).fetchone()
    return dict(row) if row else None


def set_watcher_enabled(watcher_id: str, enabled: bool) -> bool:
    cur = _conn.execute("UPDATE watchers SET enabled = ? WHERE id = ?",
                        (1 if enabled else 0, watcher_id))
    _conn.commit()
    return cur.rowcount > 0


def delete_watcher(watcher_id: str) -> None:
    for table in ("watch_seen", "watch_runs"):
        _conn.execute(f"DELETE FROM {table} WHERE watcher_id = ?", (watcher_id,))
    _conn.execute("DELETE FROM watchers WHERE id = ?", (watcher_id,))
    _conn.commit()


def watcher_fired(watcher_id: str) -> None:
    _conn.execute("UPDATE watchers SET last_fired = ?, runs = runs + 1 WHERE id = ?",
                  (time.time(), watcher_id))
    _conn.commit()


# What each watcher has already accounted for. Keyed by size and mtime rather
# than by path alone, so a file replaced with a new version is seen again.

def seen_files(watcher_id: str) -> dict[str, tuple[int, float]]:
    return {
        r["path"]: (r["size"], r["mtime"])
        for r in _conn.execute(
            "SELECT path, size, mtime FROM watch_seen WHERE watcher_id = ?", (watcher_id,))
    }


def mark_seen(watcher_id: str, path: str, size: int, mtime: float) -> None:
    _conn.execute(
        "INSERT INTO watch_seen (watcher_id, path, size, mtime) VALUES (?, ?, ?, ?) "
        "ON CONFLICT(watcher_id, path) DO UPDATE SET size = excluded.size, "
        "mtime = excluded.mtime",
        (watcher_id, path, size, mtime))
    _conn.commit()


def forget_seen(watcher_id: str, path: str) -> None:
    _conn.execute("DELETE FROM watch_seen WHERE watcher_id = ? AND path = ?",
                  (watcher_id, path))
    _conn.commit()


# ------------------------------------------------------------- watcher runs

def start_run(watcher_id: str, path: str, session_id: str,
              kind: str = "watcher", late: bool = False) -> int:
    cur = _conn.execute(
        "INSERT INTO watch_runs (watcher_id, path, session_id, status, started_at, "
        "kind, late) VALUES (?, ?, ?, 'running', ?, ?, ?)",
        (watcher_id, path, session_id, time.time(), kind, 1 if late else 0))
    _conn.commit()
    return int(cur.lastrowid)


def finish_run(run_id: int, status: str, summary: str) -> None:
    _conn.execute(
        "UPDATE watch_runs SET status = ?, summary = ?, ended_at = ? WHERE id = ?",
        (status, summary[:2000], time.time(), run_id))
    _conn.commit()


def list_runs(limit: int = 30, unseen_only: bool = False) -> list[dict]:
    sql = "SELECT * FROM watch_runs"
    if unseen_only:
        sql += " WHERE seen_at IS NULL"
    return [dict(r) for r in _conn.execute(sql + " ORDER BY id DESC LIMIT ?", (limit,))]


def mark_runs_seen(run_ids: list[int]) -> None:
    if not run_ids:
        return
    marks = ",".join("?" for _ in run_ids)
    _conn.execute(f"UPDATE watch_runs SET seen_at = ? WHERE id IN ({marks})",
                  [time.time(), *run_ids])
    _conn.commit()


# ----------------------------------------------------------- approval queue
#
# Unattended work still hits confirmation gates, and there is nobody there to
# answer them. The work stops and the question is kept, so it can be answered in
# one pass on return -- rather than being auto-approved, which would make the
# gate decorative, or dropped, which would make the watcher unreliable.

def enqueue_approval(run_id: int, session_id: str, tool_name: str,
                     payload: dict, reason: str) -> int:
    cur = _conn.execute(
        "INSERT INTO approval_queue (run_id, session_id, tool_name, payload, reason, "
        "created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (run_id, session_id, tool_name, json.dumps(payload), reason, time.time()))
    _conn.commit()
    return int(cur.lastrowid)


def open_approvals() -> list[dict]:
    return [
        {**dict(r), "payload": json.loads(r["payload"])}
        for r in _conn.execute(
            "SELECT * FROM approval_queue WHERE decided_at IS NULL ORDER BY id")
    ]


def get_approval(approval_id: int) -> dict | None:
    row = _conn.execute("SELECT * FROM approval_queue WHERE id = ?",
                        (approval_id,)).fetchone()
    if row is None:
        return None
    return {**dict(row), "payload": json.loads(row["payload"])}


def decide_approval(approval_id: int, decision: str) -> bool:
    cur = _conn.execute(
        "UPDATE approval_queue SET decision = ?, decided_at = ? "
        "WHERE id = ? AND decided_at IS NULL",
        (decision, time.time(), approval_id))
    _conn.commit()
    return cur.rowcount > 0


# ---------------------------------------------------------------- routines

def save_routine(routine: dict) -> None:
    routine.setdefault("task_id", None)
    _conn.execute(
        """INSERT INTO routines (id, name, at, days, instruction, enabled,
                                 created_at, task_id)
           VALUES (:id, :name, :at, :days, :instruction, :enabled, :created_at,
                   :task_id)
           ON CONFLICT(id) DO UPDATE SET
             name = excluded.name, at = excluded.at, days = excluded.days,
             instruction = excluded.instruction, enabled = excluded.enabled""",
        routine,
    )
    _conn.commit()


def list_routines(only_enabled: bool = False) -> list[dict]:
    sql = "SELECT * FROM routines"
    if only_enabled:
        sql += " WHERE enabled = 1"
    return [dict(r) for r in _conn.execute(sql + " ORDER BY at, created_at")]


def get_routine(routine_id: str) -> dict | None:
    row = _conn.execute("SELECT * FROM routines WHERE id = ?", (routine_id,)).fetchone()
    return dict(row) if row else None


def set_routine_enabled(routine_id: str, enabled: bool) -> bool:
    cur = _conn.execute("UPDATE routines SET enabled = ? WHERE id = ?",
                        (1 if enabled else 0, routine_id))
    _conn.commit()
    return cur.rowcount > 0


def delete_routine(routine_id: str) -> None:
    _conn.execute("DELETE FROM watch_runs WHERE watcher_id = ?", (routine_id,))
    _conn.execute("DELETE FROM routines WHERE id = ?", (routine_id,))
    _conn.commit()


def routine_ran(routine_id: str, day: str) -> None:
    """Stamped with the *date*, not a timestamp.

    "Has today's run happened" is the only question that matters for a daily
    routine, and asking it of a date cannot go wrong the way arithmetic on
    timestamps can when a machine sleeps, wakes, or crosses a clock change.
    """
    _conn.execute(
        "UPDATE routines SET last_run_date = ?, last_run_at = ?, runs = runs + 1 "
        "WHERE id = ?",
        (day, time.time(), routine_id))
    _conn.commit()


# ------------------------------------------------------------------- tasks

def save_task(task: dict) -> None:
    _conn.execute(
        """INSERT INTO tasks (id, title, goal, status, created_at, updated_at)
           VALUES (:id, :title, :goal, :status, :created_at, :updated_at)
           ON CONFLICT(id) DO UPDATE SET
             title = excluded.title, goal = excluded.goal,
             status = excluded.status, updated_at = excluded.updated_at""",
        task,
    )
    _conn.commit()


def touch_task(task_id: str) -> None:
    _conn.execute("UPDATE tasks SET updated_at = ? WHERE id = ?", (time.time(), task_id))
    _conn.commit()


def get_task(task_id: str) -> dict | None:
    row = _conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return dict(row) if row else None


def list_tasks(status: str | None = None, limit: int = 50) -> list[dict]:
    sql = "SELECT * FROM tasks"
    params: list = []
    if status:
        sql += " WHERE status = ?"
        params.append(status)
    sql += " ORDER BY updated_at DESC LIMIT ?"
    params.append(limit)
    return [dict(r) for r in _conn.execute(sql, params)]


def link_session(task_id: str, session_id: str) -> None:
    _conn.execute(
        "INSERT OR IGNORE INTO task_sessions (task_id, session_id, joined_at) "
        "VALUES (?, ?, ?)", (task_id, session_id, time.time()))
    _conn.commit()


def task_for_session(session_id: str) -> str | None:
    row = _conn.execute(
        "SELECT task_id FROM task_sessions WHERE session_id = ? "
        "ORDER BY joined_at DESC LIMIT 1", (session_id,)).fetchone()
    return row["task_id"] if row else None


def sessions_for_task(task_id: str) -> list[str]:
    return [r["session_id"] for r in _conn.execute(
        "SELECT session_id FROM task_sessions WHERE task_id = ? ORDER BY joined_at",
        (task_id,))]


def add_task_note(task_id: str, kind: str, text: str,
                  session_id: str | None = None) -> int:
    cur = _conn.execute(
        "INSERT INTO task_notes (task_id, kind, text, session_id, ts) "
        "VALUES (?, ?, ?, ?, ?)", (task_id, kind, text[:1000], session_id, time.time()))
    _conn.execute("UPDATE tasks SET updated_at = ? WHERE id = ?", (time.time(), task_id))
    _conn.commit()
    return int(cur.lastrowid)


def task_notes(task_id: str, kind: str | None = None,
               open_only: bool = False) -> list[dict]:
    sql = "SELECT * FROM task_notes WHERE task_id = ?"
    params: list = [task_id]
    if kind:
        sql += " AND kind = ?"
        params.append(kind)
    if open_only:
        sql += " AND settled_at IS NULL"
    return [dict(r) for r in _conn.execute(sql + " ORDER BY id", params)]


def settle_task_note(note_id: int) -> bool:
    cur = _conn.execute(
        "UPDATE task_notes SET settled_at = ? WHERE id = ? AND settled_at IS NULL",
        (time.time(), note_id))
    _conn.commit()
    return cur.rowcount > 0


def changes_for_sessions(session_ids: list[str]) -> list[dict]:
    """Every journal entry belonging to any of these sessions."""
    if not session_ids:
        return []
    marks = ",".join("?" for _ in session_ids)
    rows = _conn.execute(
        f"SELECT * FROM journal WHERE session_id IN ({marks}) ORDER BY id", session_ids)
    return [{**dict(r), "changes": json.loads(r["changes"])} for r in rows]


# ------------------------------------------------------------------- grants

def save_grant(record: dict) -> None:
    _conn.execute(
        "INSERT INTO grants (path, reason, mode, granted_at) "
        "VALUES (:path, :reason, :mode, :granted_at) "
        "ON CONFLICT(path) DO UPDATE SET reason = excluded.reason, "
        "mode = excluded.mode, granted_at = excluded.granted_at",
        record)
    _conn.commit()


def list_grants() -> list[dict]:
    return [dict(r) for r in _conn.execute(
        "SELECT * FROM grants ORDER BY granted_at DESC")]


def delete_grant(path: str) -> bool:
    cur = _conn.execute("DELETE FROM grants WHERE path = ?", (path,))
    _conn.commit()
    return cur.rowcount > 0


# ----------------------------------------------------------------- settings

def load_settings() -> dict:
    out = {}
    for row in _conn.execute("SELECT key, value FROM settings"):
        try:
            out[row["key"]] = json.loads(row["value"])
        except ValueError:
            out[row["key"]] = row["value"]
    return out


def save_settings(values: dict) -> None:
    for key, value in (values or {}).items():
        _conn.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, json.dumps(value)))
    _conn.commit()
