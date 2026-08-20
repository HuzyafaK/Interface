"""A ranked index of the workspace, kept in SQLite's FTS5.

`search_content` answers "where does this exact string appear". That is the right
tool when you know the string. Most of the time you do not — you remember writing
something about the budget, not the word you used.

FTS5 ships inside Python's own sqlite3: tokenisation, an inverted index and BM25
ranking, with no new dependency and nothing to download. That matters more than
it sounds. The obvious alternative is an embedding index, which means pulling an
embedding model, holding it in the same VRAM the assistant is already fighting
for, and re-embedding on every write. BM25 gets most of the value for none of
that cost, and it never returns a confidently wrong neighbour.

The index is maintained by mtime, so refreshing an unchanged workspace reads no
file bodies at all. An embedding layer can sit on top of this later; the tool
interface will not change.
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from .config import STATE_DIR, WORKSPACE

INDEX_PATH = STATE_DIR / "workspace-index.db"

# Files worth indexing. Binary formats are skipped: their bytes are noise, and
# reading them would be the slowest part of every refresh.
TEXT_SUFFIXES = {
    ".txt", ".md", ".markdown", ".rst", ".log", ".csv", ".tsv", ".json", ".yaml",
    ".yml", ".toml", ".ini", ".cfg", ".env", ".py", ".js", ".ts", ".jsx", ".tsx",
    ".html", ".css", ".scss", ".sql", ".sh", ".bat", ".ps1", ".java", ".c", ".h",
    ".cpp", ".hpp", ".cs", ".go", ".rs", ".rb", ".php", ".swift", ".kt", ".r",
    ".xml", ".svg", ".tex", ".gitignore", ".dockerfile",
}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".idea",
             "dist", "build", ".assistant-state"}

MAX_FILE_BYTES = 2_000_000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    path   TEXT PRIMARY KEY,
    mtime  REAL NOT NULL,
    size   INTEGER NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5(
    path UNINDEXED, body, tokenize='porter unicode61'
);
"""


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(INDEX_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(_SCHEMA)
    return conn


_conn = _connect()


def _indexable(path: Path) -> bool:
    if any(part in SKIP_DIRS for part in path.parts):
        return False
    if not path.is_file():
        return False
    suffix = path.suffix.lower()
    return (suffix in TEXT_SUFFIXES or path.name.lower() in TEXT_SUFFIXES) and \
        path.stat().st_size <= MAX_FILE_BYTES


def refresh(root: Path | None = None) -> dict:
    """Bring the index in line with disk. Cheap when nothing changed."""
    root = root or WORKSPACE
    started = time.time()
    seen: set[str] = set()
    added = updated = removed = 0

    known = {r["path"]: (r["mtime"], r["size"])
             for r in _conn.execute("SELECT path, mtime, size FROM files")}

    for path in root.rglob("*"):
        try:
            if not _indexable(path):
                continue
            stat = path.stat()
        except OSError:
            continue
        rel = str(path.relative_to(root)).replace("\\", "/")
        seen.add(rel)

        previous = known.get(rel)
        if previous and abs(previous[0] - stat.st_mtime) < 1e-6 and previous[1] == stat.st_size:
            continue  # unchanged: never read the body

        try:
            body = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue

        _conn.execute("DELETE FROM docs WHERE path = ?", (rel,))
        _conn.execute("INSERT INTO docs (path, body) VALUES (?, ?)", (rel, body))
        _conn.execute(
            "INSERT INTO files (path, mtime, size) VALUES (?,?,?) "
            "ON CONFLICT(path) DO UPDATE SET mtime=excluded.mtime, size=excluded.size",
            (rel, stat.st_mtime, stat.st_size),
        )
        if previous:
            updated += 1
        else:
            added += 1

    for gone in set(known) - seen:
        _conn.execute("DELETE FROM docs WHERE path = ?", (gone,))
        _conn.execute("DELETE FROM files WHERE path = ?", (gone,))
        removed += 1

    _conn.commit()
    return {"added": added, "updated": updated, "removed": removed,
            "indexed": len(seen), "seconds": round(time.time() - started, 2)}


def _fts_query(text: str) -> str:
    """Turn natural language into an FTS5 query.

    Quoting each term keeps punctuation from being read as FTS5 operators, and
    OR rather than AND means a five-word question still matches a file that
    contains four of them -- ranking sorts out which is best.
    """
    terms = [t for t in "".join(c if c.isalnum() else " " for c in text).split() if len(t) > 1]
    if not terms:
        return ""
    return " OR ".join(f'"{t}"' for t in terms[:12])


def search(query: str, limit: int = 8) -> list[dict]:
    """Best-matching files, with the lines that earned the match."""
    fts = _fts_query(query)
    if not fts:
        return []
    rows = _conn.execute(
        "SELECT path, body, rank FROM docs WHERE docs MATCH ? ORDER BY rank LIMIT ?",
        (fts, limit),
    ).fetchall()

    # FTS5 matched with a Porter stemmer, so picking the lines to show has to
    # approximate the same thing: "spending" must be able to surface a line that
    # says "spend". A shared prefix is a cheap stand-in for a shared stem.
    wanted = {t.lower() for t in "".join(
        c if c.isalnum() else " " for c in query).split() if len(t) > 2}
    stems = {t[:5] for t in wanted}

    results = []
    for row in rows:
        lines = []
        for number, line in enumerate(row["body"].splitlines(), 1):
            lowered = line.lower()
            hits = sum(1 for stem in stems if stem in lowered)
            if hits:
                lines.append((hits, number, line.strip()[:240]))
        lines.sort(key=lambda item: (-item[0], item[1]))
        results.append({
            "path": row["path"],
            "score": round(-row["rank"], 3),
            "lines": [{"line": n, "text": t} for _, n, t in lines[:4]],
        })
    return results


def stats() -> dict:
    row = _conn.execute("SELECT COUNT(*) AS n FROM files").fetchone()
    return {"files_indexed": row["n"], "path": str(INDEX_PATH)}
