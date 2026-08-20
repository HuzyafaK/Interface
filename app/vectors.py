"""Retrieval that survives paraphrase, when the machine can afford it.

FTS5 is strong, free and already here, and it has one specific hole: it matches
words. Ask for *"the thing about hiring"* when the note says *"recruitment"* and
BM25 returns nothing, because nothing was misspelled — the words simply differ.
That is the failure an embedding index fixes and no amount of stemming will.

Three decisions, in the order they matter.

**Hybrid, not replacement.** Vectors are worse than BM25 at exactly what BM25 is
best at: a filename, an error code, a function name, anything where the literal
string *is* the query. So both run and the rankings are fused with **reciprocal
rank fusion** — no score calibration, no tuning constant per corpus, and a
document that either method liked strongly ends up near the top. Cheap, and the
current standard for good reason.

**Nothing is downloaded.** An embedding model is a few hundred megabytes on
someone else's disk and this is a local-first product; pulling one uninvited is
exactly the behaviour it exists to avoid. So the feature detects a model that is
already installed, uses it, and otherwise stays on FTS5 and says which one it
used — the same ladder the web search uses, for the same reason.

**Staleness is the real failure mode**, which is why this was not built first.
An index that quietly answers from last week's version of a file is worse than
no index. So embeddings are keyed by content hash: a file whose bytes have not
changed is never re-embedded, and one whose bytes have changed cannot return a
stale vector, because the row is keyed on the hash that no longer matches.
"""
from __future__ import annotations

import array
import asyncio
import hashlib
import math
import re
import sqlite3
from pathlib import Path

from .config import STATE_DIR, WORKSPACE

DB_PATH = STATE_DIR / "vectors.db"

# Models that produce embeddings rather than text. Ollama does not report a
# capability for this on every build, so the name is the honest signal.
EMBEDDING_HINTS = ("embed", "bge", "gte-", "minilm", "e5-")

# A passage is a paragraph or two: long enough to carry a thought, short enough
# that its vector means one thing rather than an average of five.
MIN_CHUNK = 200
MAX_CHUNK = 1200

# Below this, a "match" is noise and is dropped rather than ranked.
#
# Measured on this model, over this workspace. Real matches land between 0.61
# and 0.78; unrelated documents sit between 0.42 and 0.54; and the deliberate
# nonsense query "xylophone quantum banana" tops out at 0.512 -- against a long
# fetched web page, which is the shape of the problem. A document split into a
# hundred chunks gets a hundred draws at being vaguely close to anything, so
# without a floor it becomes the answer to every question.
#
# Returning nothing from the meaning side is the right outcome for a query that
# has no meaning match: BM25 still ran, and it is better at literal queries
# anyway. The number is model-specific -- cosine ranges differ -- so it lives
# here with its measurement rather than being buried as a magic constant.
MIN_SIMILARITY = 0.55

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    path     TEXT NOT NULL,
    digest   TEXT NOT NULL,
    ordinal  INTEGER NOT NULL,
    body     TEXT NOT NULL,
    vector   BLOB NOT NULL,
    model    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_path ON chunks (path);
CREATE UNIQUE INDEX IF NOT EXISTS chunks_unique ON chunks (path, digest, ordinal);
"""

_conn: sqlite3.Connection | None = None


def _db() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=30)
        _conn.row_factory = sqlite3.Row
        # Two windows of this app are a supported case, and both will index. WAL
        # lets a reader carry on while a writer works, and the busy timeout
        # turns the remaining overlap into a short wait rather than a raised
        # "database is locked" in the middle of someone's search.
        # Order matters: `busy_timeout` first, or the WAL pragma itself -- which
        # needs a moment of exclusive access -- raises "database is locked"
        # instead of waiting for it. Measured, while a second process indexed.
        _conn.execute("PRAGMA busy_timeout=30000")
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.executescript(_SCHEMA)
    return _conn


# One index build at a time in this process. Two are not twice as fast; they are
# the same work done twice, competing for the same model.
_refreshing = asyncio.Lock()


async def available_model() -> str | None:
    """An embedding model already on this machine, or None."""
    from . import ollama_client, settings

    try:
        installed = await ollama_client.installed_models()
    except Exception:
        return None
    for entry in installed:
        name = entry["name"].lower()
        if any(hint in name for hint in EMBEDDING_HINTS):
            return entry["name"]
    return None


def split(text: str) -> list[str]:
    out: list[str] = []
    buffer = ""
    for block in re.split(r"\n\s*\n", text or ""):
        block = block.strip()
        if not block:
            continue
        if len(block) > MAX_CHUNK:
            for piece in re.findall(r".{1,%d}(?:\s|$)" % MAX_CHUNK, block, re.S):
                if len(piece.strip()) >= 60:
                    out.append(piece.strip())
            continue
        buffer = (buffer + "\n\n" + block).strip() if buffer else block
        if len(buffer) >= MIN_CHUNK:
            out.append(buffer)
            buffer = ""
    if len(buffer) >= 60:
        out.append(buffer)
    return out


async def _embed(model: str, texts: list[str]) -> list[list[float]]:
    from .ollama_client import request_with_retry

    out = []
    for text in texts:
        response = await request_with_retry(
            "POST", "/api/embeddings", json={"model": model, "prompt": text[:8000]},
            timeout=60)
        data = response.json()
        vector = data.get("embedding") or []
        if vector:
            out.append(vector)
        else:
            out.append([])
    return out


def _pack(vector: list[float]) -> bytes:
    magnitude = math.sqrt(sum(v * v for v in vector)) or 1.0
    return array.array("f", [v / magnitude for v in vector]).tobytes()


def _unpack(blob: bytes) -> array.array:
    values = array.array("f")
    values.frombytes(blob)
    return values


async def refresh(root: Path | None = None) -> dict:
    """Bring the vector index level with the workspace. Incremental by content.

    A file whose bytes have not changed is skipped without being read into the
    model, which is what makes this affordable to run on every search rather
    than on a schedule nobody remembers to set.
    """
    from . import index as fts_index

    if _refreshing.locked():
        return {"model": None, "embedded": 0, "note": "already indexing"}

    model = await available_model()
    if not model:
        return {"model": None, "embedded": 0,
                "note": "no embedding model is installed, so search stays on "
                        "exact and stemmed matching"}

    async with _refreshing:
        return await _refresh_now(root, model)


async def _refresh_now(root: Path | None, model: str) -> dict:
    from . import index as fts_index

    base = root or WORKSPACE
    conn = _db()
    seen_paths = set()
    embedded = 0
    for path in base.rglob("*"):
        if not path.is_file() or not fts_index._indexable(path):
            continue
        try:
            raw = path.read_text(encoding="utf-8", errors="strict")
        except (OSError, UnicodeDecodeError):
            continue
        rel = str(path.relative_to(base)).replace("\\", "/")
        seen_paths.add(rel)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        current = conn.execute(
            "SELECT digest FROM chunks WHERE path = ? LIMIT 1", (rel,)).fetchone()
        if current and current["digest"] == digest:
            continue  # unchanged: a stale vector is not reachable by construction

        conn.execute("DELETE FROM chunks WHERE path = ?", (rel,))
        pieces = split(raw)
        if not pieces and raw.strip():
            # A short file is one passage, not no passages.
            #
            # `split` drops fragments under sixty characters because a fragment
            # that short is a heading or a stray line, and its vector means
            # nothing. A whole *file* that short is a note -- and a 49-character
            # recipe was silently absent from the index entirely, which is
            # exactly the thing someone would search for.
            pieces = [raw.strip()]
        if not pieces:
            continue
        vectors = await _embed(model, pieces)
        for ordinal, (body, vector) in enumerate(zip(pieces, vectors)):
            if not vector:
                continue
            conn.execute(
                "INSERT OR REPLACE INTO chunks (path, digest, ordinal, body, vector, model) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (rel, digest, ordinal, body, _pack(vector), model))
            embedded += 1
        conn.commit()

    # Files that are gone take their vectors with them.
    for row in conn.execute("SELECT DISTINCT path FROM chunks").fetchall():
        if row["path"] not in seen_paths:
            conn.execute("DELETE FROM chunks WHERE path = ?", (row["path"],))
    conn.commit()
    return {"model": model, "embedded": embedded,
            "note": f"meaning-based search is on, using {model}"}


async def similar(query: str, limit: int = 8) -> list[dict]:
    model = await available_model()
    if not model:
        return []
    conn = _db()
    rows = conn.execute("SELECT path, body, vector FROM chunks").fetchall()
    if not rows:
        return []
    vectors = await _embed(model, [query])
    if not vectors or not vectors[0]:
        return []
    needle = _unpack(_pack(vectors[0]))

    scored = []
    for row in rows:
        candidate = _unpack(row["vector"])
        if len(candidate) != len(needle):
            continue  # a different model produced this; it is not comparable
        scored.append((sum(a * b for a, b in zip(needle, candidate)),
                       row["path"], row["body"]))
    scored.sort(reverse=True)

    # One result per file, keeping its best passage.
    #
    # Measured: a long fetched Wikipedia page came top of every query, including
    # ones it had nothing to do with. Not because any passage matched well, but
    # because a document split into 140 chunks gets 140 chances at a high rank,
    # and the fusion below counts each one. Length is not relevance.
    best: dict[str, tuple[float, str]] = {}
    for score, path, body in scored:
        if path not in best:
            best[path] = (score, body)
    ranked = sorted(((s, p, b) for p, (s, b) in best.items()), reverse=True)
    return [{"path": p, "snippet": b[:400], "score": round(s, 4)}
            for s, p, b in ranked[:limit] if s >= MIN_SIMILARITY]


async def hybrid_search(query: str, limit: int = 8) -> dict:
    """BM25 and meaning, fused. Falls back to BM25 alone with a note.

    Reciprocal rank fusion rather than a weighted score: the two methods produce
    numbers that are not on the same scale and never will be, and every attempt
    to normalise them needs a constant tuned per corpus. Ranks are comparable by
    construction.
    """
    from . import index as fts_index

    literal = fts_index.search(query, limit=limit * 2)
    meaning = await similar(query, limit=limit * 2)
    if not meaning:
        return {"results": literal[:limit], "method": "exact",
                "note": "matched on words. Installing an embedding model would "
                        "also match on meaning — `ollama pull nomic-embed-text`"}

    K = 60  # the usual RRF constant; the ranking is insensitive to it
    fused: dict[str, dict] = {}
    for rank, hit in enumerate(literal):
        entry = fused.setdefault(hit["path"], {"path": hit["path"], "score": 0.0,
                                               "lines": hit.get("lines"), "snippet": ""})
        entry["score"] += 1.0 / (K + rank + 1)
    for rank, hit in enumerate(meaning):
        entry = fused.setdefault(hit["path"], {"path": hit["path"], "score": 0.0,
                                               "lines": None, "snippet": ""})
        entry["score"] += 1.0 / (K + rank + 1)
        entry["snippet"] = entry["snippet"] or hit["snippet"]
    ranked = sorted(fused.values(), key=lambda e: -e["score"])[:limit]
    return {"results": ranked, "method": "hybrid",
            "note": "matched on both words and meaning"}


def stats() -> dict:
    conn = _db()
    row = conn.execute(
        "SELECT COUNT(*) AS chunks, COUNT(DISTINCT path) AS files FROM chunks"
    ).fetchone()
    model = conn.execute("SELECT model FROM chunks LIMIT 1").fetchone()
    return {"chunks": row["chunks"], "files": row["files"],
            "model": model["model"] if model else None}
