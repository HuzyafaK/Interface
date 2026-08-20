"""Folders outside the workspace that the user has explicitly opened up.

The workspace boundary is the reason every other guarantee in this project can
be made at all: the sandbox, the journal, the undo. So it is not loosened. What
this adds is a **grant** — one folder, named by the user, confirmed at a gate
with the path in front of them, and revocable.

Two decisions worth stating, because both are refusals.

**A grant is read-only unless the user says otherwise, and writing is a second,
blunter question.** Undo works because `journal.py` watches a folder; a write
into un-journalled space could not be taken back, and everything unattended in
this product rests on reversibility. So the two are tied together and cannot
come apart: opening a folder for writing is what puts it under the journal, and
being under the journal is the only reason writing is allowed. A read-only grant
is deliberately *not* journalled — the assistant did nothing there, so there is
nothing to reverse, and walking a thousand-file Downloads folder on every
writing turn would be pure cost.

**Some folders are never granted.** A grant is meant for "read my Downloads",
not for "read everything". A drive root or a system directory is not a folder in
any useful sense — it is the whole machine — and the places where credentials
live are exactly what an injected web page would ask for. Refusing them costs a
user almost nothing and removes the worst outcome.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from . import store
from .config import WORKSPACE


class GrantError(Exception):
    """The folder cannot be granted, and the user must hear why."""


# Directories whose contents are credentials, keys, or the operating system.
# Matched on the resolved path, so a symlink or a relative walk cannot dodge it.
_FORBIDDEN_NAMES = {
    ".ssh", ".aws", ".gnupg", ".gpg", ".kube", ".docker", ".config/gcloud",
    "appdata/roaming/microsoft/crypto", "appdata/local/microsoft/credentials",
    "system32", "syswow64", "windows", "program files", "program files (x86)",
    "programdata", "/etc", "/proc", "/sys", "/boot", "/private/etc",
    "library/keychains",
}


def _forbidden(path: Path) -> str | None:
    text = path.as_posix().lower()
    # A drive root, or `/`. Granting one is granting the machine.
    if path.parent == path or len(path.parts) <= 1:
        return "that is the whole drive, not a folder"
    for name in _FORBIDDEN_NAMES:
        if text.endswith("/" + name) or f"/{name}/" in text + "/":
            return f"{path.name} holds credentials or system files"
    # The home directory itself is every one of the above at once.
    if path == Path.home().resolve():
        return ("that is your entire home folder — name the specific folder you "
                "want it to read, such as Downloads or Documents")
    return None


def normalise(path_text: str) -> Path:
    raw = (path_text or "").strip().strip('"').strip("'")
    if not raw:
        raise GrantError("say which folder")
    candidate = Path(os.path.expandvars(raw)).expanduser()
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        raise GrantError(f"that path could not be read: {exc}")
    if not resolved.exists():
        raise GrantError(f"{resolved} does not exist")
    if not resolved.is_dir():
        raise GrantError(f"{resolved} is a file, not a folder")
    if resolved == WORKSPACE or WORKSPACE in resolved.parents:
        raise GrantError("that is already inside the workspace")
    if (reason := _forbidden(resolved)):
        raise GrantError(f"that folder cannot be opened up: {reason}")
    return resolved


def grant(path_text: str, reason: str = "", writable: bool = False) -> dict:
    folder = normalise(path_text)
    record = {
        "path": str(folder),
        "reason": (reason or "").strip()[:200],
        "granted_at": time.time(),
        "mode": "write" if writable else "read",
    }
    if writable:
        _check_size_for_writing(folder)
    store.save_grant(record)
    if writable:
        # A folder that can be written must be journalled before anything is
        # written to it, or the first change would have no "before" to restore.
        from . import journal

        journal.sync()
    return record


# Being writable means being journalled, and being journalled means the store
# keeps a copy of every file in there. That is the right trade for a documents
# folder and the wrong one for a source tree with a build directory in it, so
# there is a ceiling and it is explained rather than silently enforced.
MAX_WRITABLE_FILES = 4000
MAX_WRITABLE_BYTES = 2 * 1024 ** 3


def _check_size_for_writing(folder: Path) -> None:
    from .journal import SKIP_DIRS

    files = 0
    total = 0
    for root, dirs, names in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in names:
            files += 1
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                pass
            if files > MAX_WRITABLE_FILES or total > MAX_WRITABLE_BYTES:
                raise GrantError(
                    f"{folder} is too large to open for writing: opening it for "
                    "writing means keeping a copy of everything in it, so that "
                    "changes can be undone. Name a smaller folder inside it, or "
                    "open this one for reading only."
                )


def revoke(path_text: str) -> bool:
    try:
        folder = str(Path(path_text).expanduser().resolve())
    except OSError:
        folder = path_text
    return store.delete_grant(folder) or store.delete_grant(path_text)


def granted() -> list[dict]:
    return store.list_grants()


def _inside(path: Path, modes: tuple[str, ...]) -> bool:
    for record in store.list_grants():
        if record.get("mode", "read") not in modes:
            continue
        root = Path(record["path"])
        try:
            if path == root or root in path.parents:
                return True
        except OSError:
            continue
    return False


def readable(path: Path) -> bool:
    """Is this path inside a folder the user has opened up at all?"""
    return _inside(path, ("read", "write"))


def writable(path: Path) -> bool:
    """Is this path inside a folder opened up for writing?

    Separate from `readable` and a much higher bar, because a write outside the
    workspace is only defensible once `journal.py` is watching that folder --
    which is what makes it reversible, which is what everything else here rests
    on.
    """
    return _inside(path, ("write",))


def describe() -> str:
    """One line for the model, so it knows what it may look at."""
    records = store.list_grants()
    if not records:
        return ""
    lines = [
        f"- {r['path']} ("
        + ("read and write" if r.get("mode") == "write" else "read-only")
        + ")" + (f" — {r['reason']}" if r["reason"] else "")
        for r in records
    ]
    return (
        "\nFolders outside the workspace that the user has opened up. A "
        "read-only one can be read but never written to:\n"
        + "\n".join(lines) + "\n"
    )
