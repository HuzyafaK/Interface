"""Every change to the workspace, recorded and reversible.

The reason this exists before anything autonomous does:

    Confirmation does not scale to unattended work; reversal does.

A confirmation dialog assumes someone is sitting there to answer it. The moment
the assistant does anything on a schedule, in the background, or across a long
multi-step task, there is no one to ask -- and "it edited eleven files and I do
not know which" is the failure that ends trust in a tool permanently. So the
guarantee this module makes is narrow and absolute: **anything the assistant did
to your files can be put back exactly as it was, in one action.**

Where the recording happens matters. Instrumenting `write_file` would have been
half a page of code and would have missed the case that actually needs it: code
the model wrote, running in the sandbox, writing files nobody enumerated. So the
journal does not trust tools to declare their effects. It watches the workspace
itself, before and after, and records what really changed.

How it stays cheap: a scan is `stat` only. A file is re-hashed and copied into
the store solely when its size or mtime differs from what the manifest already
recorded, so an unchanged workspace costs one directory walk and no I/O. The
store is content-addressed, so ten snapshots of a file that never changed cost
one copy of it.

What it deliberately does not do: version the user's own edits. This records
what *the assistant* did, between the moment before a tool ran and the moment
after. Anything else on disk is the user's, and not ours to roll back.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from .config import STATE_DIR, WORKSPACE

JOURNAL_DIR = STATE_DIR / "journal"
BLOBS = JOURNAL_DIR / "blobs"
MANIFEST = JOURNAL_DIR / "manifest.json"

# A snapshot is worth taking only where restoring it is realistic. Above this
# the file is still *recorded* as changed -- the user is told -- but its previous
# bytes are not kept, because filling a disk to protect against an edit is a
# worse failure than the edit.
MAX_BLOB_BYTES = 64 * 1024 * 1024

# Directories that are machinery, not work. Snapshotting these would record the
# assistant's own churn as if it were the user's documents.
SKIP_DIRS = {".assistant-state", ".git", "__pycache__", "node_modules", ".venv"}


@dataclass(frozen=True)
class Change:
    path: str
    action: str          # created | modified | deleted
    before: str | None   # blob digest of the previous bytes, None if it did not exist
    after: str | None    # blob digest of the new bytes, None if deleted
    recoverable: bool    # False when the previous bytes were too large to keep


def _blob_path(digest: str) -> Path:
    return BLOBS / digest[:2] / digest


def _store_blob(path: Path) -> str | None:
    """Copy a file into the content-addressed store; return its digest.

    None means the file was not kept -- too large, or unreadable. The caller
    records the change anyway and marks it unrecoverable, because a change the
    user is not told about is worse than one that cannot be undone.
    """
    try:
        if path.stat().st_size > MAX_BLOB_BYTES:
            return None
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None
    dest = _blob_path(digest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copyfile(path, dest)
        except OSError:
            return None
    return digest


def watched_roots() -> list[Path]:
    """The workspace, plus any folder the user has opened up for writing.

    Read-only grants are deliberately not walked. Undo exists to reverse what
    the assistant *did*, and it did nothing to a folder it can only read -- so
    walking one would be pure cost, and on a Downloads folder of a thousand
    files it would be cost on every writing turn forever.
    """
    from . import grants

    roots = [WORKSPACE]
    for record in grants.granted():
        if record.get("mode") == "write":
            root = Path(record["path"])
            if root.is_dir():
                roots.append(root)
    return roots


def key_for(path: Path) -> str:
    """How a file is named in the journal.

    Inside the workspace it is a relative path, as it always was, so every entry
    ever recorded still resolves. Outside it is absolute, because there is
    nothing to be relative to.
    """
    try:
        return str(path.relative_to(WORKSPACE)).replace("\\", "/")
    except ValueError:
        return str(path)


def path_for(key: str) -> Path:
    candidate = Path(key)
    return candidate if candidate.is_absolute() else WORKSPACE / key


def _walk() -> dict[str, tuple[int, float]]:
    """Every watched file, by stat only. No reads, no hashing."""
    out: dict[str, tuple[int, float]] = {}
    for base in watched_roots():
        if not base.exists():
            continue
        for root, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs
                       if d not in SKIP_DIRS and not d.startswith(".assistant")]
            for name in files:
                full = Path(root) / name
                try:
                    st = full.stat()
                except OSError:
                    continue
                out[key_for(full)] = (st.st_size, st.st_mtime)
    return out


def _load_manifest() -> dict[str, dict]:
    try:
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_manifest(manifest: dict[str, dict]) -> None:
    JOURNAL_DIR.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest), encoding="utf-8")
    tmp.replace(MANIFEST)


def sync() -> dict[str, dict]:
    """Bring the store level with what is on disk right now, and return that view.

    Called immediately *before* a tool runs, so whatever it is about to change
    already has its previous bytes safely stored. Only files whose size or mtime
    moved since the last sync are read, which is why this is affordable on every
    tool call rather than only on the ones we guessed would write something.
    """
    manifest = _load_manifest()
    current = _walk()
    fresh: dict[str, dict] = {}
    for rel, (size, mtime) in current.items():
        known = manifest.get(rel)
        if known and known.get("size") == size and known.get("mtime") == mtime:
            fresh[rel] = known
            continue
        digest = _store_blob(path_for(rel))
        fresh[rel] = {"size": size, "mtime": mtime, "digest": digest}
    _save_manifest(fresh)
    return fresh


def _under(key: str, roots: list[Path]) -> bool:
    path = path_for(key)
    for root in roots:
        try:
            if path == root or root in path.parents:
                return True
        except OSError:
            continue
    return False


def diff(before: dict[str, dict], roots: list[Path] | None = None) -> list[Change]:
    """What changed since `before`, with the previous bytes already in the store.

    `roots` is what was being watched when `before` was taken, and passing it is
    not optional in practice -- it is the fix for a bug that deleted real files.

    Granting write access to a folder adds it to the watched set *during* a
    turn. The snapshot taken at the start of that turn knew only the workspace,
    so on the way out every file that had been sitting in the newly-watched
    folder for years looked newly created -- and "undo" therefore meant "delete
    them". Measured on a real Documents folder: 89 files recorded as created,
    and one undo removed all 89. They were recoverable, because the store is
    content-addressed and had already copied them, but that is luck rather than
    design.

    So a change is only a change if the file was somewhere already being watched
    when the snapshot was taken. Widening the view is not an event.
    """
    after = sync()
    if roots is not None:
        before = {k: v for k, v in before.items() if _under(k, roots)}
        after = {k: v for k, v in after.items() if _under(k, roots)}
    changes: list[Change] = []
    for rel, entry in after.items():
        old = before.get(rel)
        if old is None:
            changes.append(Change(rel, "created", None, entry.get("digest"), True))
        elif old.get("digest") != entry.get("digest") or old.get("size") != entry.get("size"):
            changes.append(Change(rel, "modified", old.get("digest"), entry.get("digest"),
                                  old.get("digest") is not None))
    for rel, old in before.items():
        if rel not in after:
            changes.append(Change(rel, "deleted", old.get("digest"), None,
                                  old.get("digest") is not None))
    changes.sort(key=lambda c: c.path)
    return changes


def restore(changes: list[dict]) -> dict:
    """Put the workspace back the way it was before these changes.

    Applied in reverse: what was created is removed, what was modified or deleted
    is written back from the store. A file the user has since edited themselves is
    left alone and reported -- undoing the assistant must never quietly discard
    someone's own work on top of it.
    """
    return _apply(changes, forward=False)


def reapply(changes: list[dict]) -> dict:
    """Put back what an undo took away.

    Undo without redo is a trap rather than a safety net: one misclick and the
    work is gone with no way back, which makes people hesitate before pressing
    the button that exists to stop them hesitating. The store is
    content-addressed and already holds both sides of every change, so going
    forward again costs nothing new.

    The same protection applies in both directions. Redo writes only over what
    the undo itself left behind; if the file has moved on since, it is left
    alone and named.
    """
    return _apply(changes, forward=True)


def _apply(changes: list[dict], forward: bool) -> dict:
    """One direction or the other. `expected` is what should be on disk now,
    `wanted` is what should be there afterwards -- everything else is the same."""
    restored: list[str] = []
    skipped: list[dict] = []
    for change in changes:
        rel = change["path"]
        target = path_for(rel)
        # Undo expects to find what the assistant left; redo expects to find
        # what the undo put back. Either way, anything else means someone has
        # worked on this file since, and their work outranks the button.
        expected = change.get("after") if not forward else change.get("before")
        wanted = change.get("before") if not forward else change.get("after")

        if target.exists():
            try:
                now = hashlib.sha256(target.read_bytes()).hexdigest()
            except OSError:
                now = None
            if expected and now and now != expected:
                skipped.append({"path": rel, "why": "you changed it again since then"})
                continue
        elif expected:
            skipped.append({"path": rel, "why": "it is no longer there"})
            continue

        if wanted is None:
            # Nothing should exist afterwards: undoing a creation, or redoing a
            # deletion.
            try:
                target.unlink(missing_ok=True)
                restored.append(rel)
            except OSError as exc:
                skipped.append({"path": rel, "why": str(exc)})
            continue

        digest = wanted
        if not _blob_path(digest).exists():
            skipped.append({"path": rel, "why": "that version was not kept"})
            continue
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(_blob_path(digest), target)
            restored.append(rel)
        except OSError as exc:
            skipped.append({"path": rel, "why": str(exc)})

    sync()  # the workspace just moved; the manifest has to follow
    return {"restored": restored, "skipped": skipped}


def describe(changes: list[dict]) -> str:
    """One line a person can read, not a diff."""
    if not changes:
        return "nothing changed"
    verbs: dict[str, list[str]] = {}
    for c in changes:
        verbs.setdefault(c["action"], []).append(c["path"])
    parts = []
    for action in ("created", "modified", "deleted"):
        names = verbs.get(action) or []
        if not names:
            continue
        shown = ", ".join(names[:2])
        if len(names) > 2:
            shown += f" and {len(names) - 2} more"
        parts.append(f"{action} {shown}")
    return "; ".join(parts)


def as_dicts(changes: list[Change]) -> list[dict]:
    return [c.__dict__ for c in changes]


# How long a change stays undoable. Regret about a file edit arrives within
# hours, occasionally days, effectively never after a month -- and a store that
# grows forever is a bug that reports itself a year later as "the app is
# eating my disk".
KEEP_DAYS = 30


def prune(keep_days: int = KEEP_DAYS) -> dict:
    """Drop entries past their usefulness, then any bytes nothing points at.

    Order matters: blobs are removed only after the rows referencing them are
    gone, and the live manifest is always treated as a reference, so the bytes
    backing files currently on disk are never collected.
    """
    from . import store

    dropped = store.forget_changes_before(time.time() - keep_days * 86400)

    keep: set[str] = set()
    for entry in _load_manifest().values():
        if entry.get("digest"):
            keep.add(entry["digest"])
    for entry in store.list_changes(None, limit=100000, include_undone=True):
        for change in entry["changes"]:
            keep.update(d for d in (change.get("before"), change.get("after")) if d)

    removed = 0
    freed = 0
    if BLOBS.exists():
        for shard in BLOBS.iterdir():
            if not shard.is_dir():
                continue
            for blob in shard.iterdir():
                if blob.name in keep:
                    continue
                try:
                    freed += blob.stat().st_size
                    blob.unlink()
                    removed += 1
                except OSError:
                    pass
            try:
                shard.rmdir()  # only succeeds if it emptied
            except OSError:
                pass
    return {"entries_dropped": dropped, "blobs_removed": removed, "bytes_freed": freed}
