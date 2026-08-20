"""Filesystem tools. All paths are resolved inside config.WORKSPACE."""
from __future__ import annotations

import fnmatch
from pathlib import Path

from ..config import MAX_TOOL_RESULT_CHARS, WORKSPACE


class ToolError(Exception):
    """Raised by a tool when it cannot complete. Surfaces as a tool_error to the model."""


def resolve(path: str | None, *, for_write: bool = True) -> Path:
    """Resolve a supplied path, or raise.

    Writes are workspace-only, always. Reads may also reach a folder the user
    has explicitly opened up at a gate.

    The asymmetry is the whole design and it is not timidity. `journal.py`
    watches the workspace, which is what makes every change reversible; a write
    into un-journalled space could not be taken back, and everything unattended
    in this product rests on being able to take things back. So a grant opens a
    folder for reading and nothing else, until the journal covers it too.
    """
    raw = (path or "").strip()
    candidate = (WORKSPACE / raw).resolve() if not Path(raw).is_absolute() else Path(raw).resolve()

    # A relative path that names an opened folder means *that* folder.
    #
    # Measured: the user asked for a note in their Documents, the folder was
    # opened for writing, and the model then wrote to "Documents/note.txt" --
    # relative, so it landed in a brand-new `Documents` directory inside the
    # workspace. It reported success, the journal agreed, and the file was
    # nowhere near where the user asked. Silent and completely wrong.
    #
    # Resolved deterministically and only where there is no ambiguity: if the
    # first segment matches an opened folder by name and the workspace has no
    # such directory of its own, the opened one is what was meant.
    if not Path(raw).is_absolute():
        head, _, tail = raw.replace("\\", "/").partition("/")
        if tail and not (WORKSPACE / head).is_dir():
            from .. import grants

            for record in grants.granted():
                root = Path(record["path"])
                if root.name.lower() == head.lower():
                    return (root / tail).resolve()

    try:
        candidate.relative_to(WORKSPACE)
        return candidate
    except ValueError:
        pass

    from .. import grants

    if not for_write and grants.readable(candidate):
        return candidate
    if for_write and grants.writable(candidate):
        # Writable only because the journal is watching it, so this change can
        # be taken back exactly like one inside the workspace.
        return candidate

    if grants.readable(candidate):
        raise ToolError(
            f"{candidate} is open for reading, not writing. To save there, call "
            f"request_folder_access with path={str(candidate.parent)!r} and "
            "also_write='true'. The user will be asked."
        )
    # The way out is named, with the argument filled in.
    #
    # Measured: asked to save a note into Documents, the model stopped and asked
    # whether to use the workspace instead -- a real question, correctly left
    # alone by the permission check, and still the wrong move, because the user
    # had already said where. An error that names the next call turns that into
    # a proposal the user can simply approve.
    action = "reading" if not for_write else "saving there"
    raise ToolError(
        f"path {raw!r} is outside the assistant workspace ({WORKSPACE}); refused. "
        f"To get access for {action}, call request_folder_access with "
        f"path={str(candidate.parent)!r}"
        + (" and also_write='true'" if for_write else "")
        + ". The user will be asked and can say no."
    )


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(WORKSPACE)).replace("\\", "/") or "."
    except ValueError:
        return str(p)


def read_file(args: dict) -> dict:
    target = resolve(args.get("path"), for_write=False)
    if not target.exists():
        raise ToolError(f"no such file: {rel(target)}")
    if target.is_dir():
        raise ToolError(f"{rel(target)} is a directory, use list_directory")
    try:
        text = target.read_text(encoding="utf-8")
        extracted_from = ""
    except UnicodeDecodeError:
        # A document is not plain text, but it is not unreadable either.
        #
        # Measured: asked what `comparison_table.docx` was about -- a file this
        # app had written itself -- `read_file` refused it as "not a UTF-8 text
        # file", the model then tried to `import docx` in the sandbox, which has
        # no third-party packages, and gave up telling the user it could not
        # find out. The extractor for exactly this had existed all along; it was
        # only reachable through the upload path.
        from .. import files as file_reader

        text, why = file_reader.extract_text(target)
        if not text:
            raise ToolError(
                f"{rel(target)} could not be read as text"
                + (f": {why}" if why else " -- it is not a text or document format"))
        extracted_from = target.suffix.lower().lstrip(".")
    # Remember which version this session saw, so a later write can tell whether
    # it would be overwriting work done since.
    from .. import collab

    collab.observed(rel(target), target.stat().st_mtime)

    truncated = len(text) > MAX_TOOL_RESULT_CHARS
    result = {
        "path": rel(target),
        "bytes": target.stat().st_size,
        "truncated": truncated,
        "content": text[:MAX_TOOL_RESULT_CHARS],
    }
    if extracted_from:
        # Said plainly, because the text is the document's words and not its
        # bytes: formatting, images and layout are not in here.
        result["extracted_from"] = extracted_from
        result["note"] = f"text extracted from the {extracted_from}; formatting is not included"
    return result


def list_directory(args: dict) -> dict:
    target = resolve(args.get("path") or ".", for_write=False)
    if not target.exists():
        raise ToolError(f"no such directory: {rel(target)}")
    if not target.is_dir():
        raise ToolError(f"{rel(target)} is a file, use read_file")
    entries = []
    for child in sorted(target.iterdir(), key=lambda c: (c.is_file(), c.name.lower())):
        try:
            st = child.stat()
        except OSError:
            continue
        entries.append(
            {
                "name": child.name,
                "type": "dir" if child.is_dir() else "file",
                "bytes": st.st_size if child.is_file() else None,
                "modified": round(st.st_mtime, 3) if child.is_file() else None,
            }
        )
    if not entries:
        # Deliberate: an empty listing is a real, meaningful answer, so it is
        # reported explicitly rather than as a blank result the model can improvise over.
        return {"path": rel(target), "entries": [], "note": "directory is empty"}

    # The answers to "which is biggest" and "what changed last", worked out here
    # rather than left to the model to eyeball.
    #
    # Measured: asked for the largest file in the workspace, it read a correct
    # listing and answered "Standup Notes.docx at 35,400 bytes", then corrected
    # itself mid-sentence to comparison_table.docx at 35,975. Both numbers were
    # right there in the tool result; comparing them was the part it could not
    # do. Every measurement in this project says the same thing -- so it is not
    # asked to. Sorting a list is the cheapest arithmetic there is, and doing it
    # here turns a comparison into a lookup.
    files = [e for e in entries if e["type"] == "file"]
    summary = {}
    if files:
        largest = max(files, key=lambda e: e["bytes"] or 0)
        newest = max(files, key=lambda e: e["modified"] or 0)
        summary = {
            "largest_file": {"name": largest["name"], "bytes": largest["bytes"]},
            "most_recently_changed": newest["name"],
            "by_size_desc": [e["name"] for e in
                             sorted(files, key=lambda e: -(e["bytes"] or 0))[:10]],
            "total_bytes": sum(e["bytes"] or 0 for e in files),
            "file_count": len(files),
        }
    # Order matters here, and it is not cosmetic.
    #
    # Tool results are truncated at MAX_TOOL_RESULT_CHARS before the model sees
    # them. With `entries` first, a folder of two hundred files produced a
    # 20,000-character payload whose tail -- containing `largest_file`, the
    # actual answer -- was cut off. The model then eyeballed the entries that
    # survived and named the largest of those: a wrong answer built entirely
    # from real numbers, which nothing downstream could catch.
    #
    # **Derived answers go before raw data, because truncation eats the tail.**
    return {"path": rel(target), "count": len(entries), **summary,
            "entries": entries[:200]}


def search_files(args: dict) -> dict:
    root = resolve(args.get("root") or args.get("path") or ".", for_write=False)
    pattern = (args.get("pattern") or "*").strip()
    if not root.is_dir():
        raise ToolError(f"{rel(root)} is not a directory")
    hits = []
    for p in root.rglob("*"):
        if p.is_file() and fnmatch.fnmatch(p.name.lower(), pattern.lower()):
            hits.append({"path": rel(p), "bytes": p.stat().st_size})
            if len(hits) >= 200:
                break
    if not hits:
        return {"root": rel(root), "pattern": pattern, "matches": [], "note": "no files matched"}
    return {"root": rel(root), "pattern": pattern, "matches": hits, "count": len(hits)}


def write_file(args: dict) -> dict:
    from .. import collab

    target = resolve(args.get("path"))
    content = args.get("content")
    if content is None:
        raise ToolError("write_file requires 'content'")
    existed = target.exists()

    # The lost-update guard. Refusing is the whole point: the model cannot know
    # what it did not read, so this cannot be left to its judgement.
    if existed:
        conflict = collab.changed_since_read(rel(target), target.stat().st_mtime)
        if conflict and not conflict["changed_by_me"]:
            raise ToolError(
                f"{rel(target)} has changed since you read it — another assistant "
                "window edited it. Your write was refused so that work is not lost. "
                "Read the file again and redo the change against the current version."
            )
    target.parent.mkdir(parents=True, exist_ok=True)
    # `newline=""` writes exactly the characters given. Without it, Python
    # translates every "\n" to "\r\n" on Windows, so reading a file and writing
    # it back rewrites every line ending in it — an edit of one word arrives as
    # a diff touching every line.
    target.write_text(content, encoding="utf-8", newline="")
    collab.record_write(rel(target))
    collab.observed(rel(target), target.stat().st_mtime)
    return {
        "path": rel(target),
        "bytes_written": len(content.encode("utf-8")),
        "overwrote_existing": existed,
    }


def write_file_needs_confirmation(args: dict) -> bool:
    """Overwriting an existing file is gated; creating a new one is not."""
    try:
        return resolve(args.get("path")).exists()
    except ToolError:
        return False


def search_content(args: dict) -> dict:
    """Grep inside files. Cheaper and more accurate than reading files one by one."""
    import re

    root = resolve(args.get("root") or ".", for_write=False)
    raw = (args.get("pattern") or "").strip()
    glob = (args.get("glob") or "*").strip()
    if not raw:
        raise ToolError("search_content requires 'pattern'")
    if not root.is_dir():
        raise ToolError(f"{rel(root)} is not a directory")
    try:
        rx = re.compile(raw, re.IGNORECASE)
    except re.error:
        rx = re.compile(re.escape(raw), re.IGNORECASE)  # treat it as literal text

    matches, scanned = [], 0
    for p in sorted(root.rglob(glob)):
        if not p.is_file() or p.stat().st_size > 2_000_000:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # binary or unreadable: not an error, just not searchable
        scanned += 1
        for lineno, line in enumerate(text.splitlines(), 1):
            if rx.search(line):
                matches.append({"path": rel(p), "line": lineno, "text": line.strip()[:300]})
                if len(matches) >= 100:
                    break
        if len(matches) >= 100:
            break

    if not matches:
        return {
            "pattern": raw,
            "matches": [],
            "files_scanned": scanned,
            "note": f"no line matched in {scanned} text file(s) under {rel(root)}",
        }
    return {"pattern": raw, "matches": matches, "count": len(matches), "files_scanned": scanned}


def _run_async(coro):
    """Run one coroutine to completion from synchronous tool code.

    A tool is a plain function by design -- that is what makes the registry, the
    grammar and the sandbox simple. The two places that genuinely need async
    work go through here rather than each inventing their own answer.
    """
    import asyncio
    import concurrent.futures

    def runner():
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(runner).result()


def search_workspace(args: dict) -> dict:
    """Ranked relevance search: find the right file when you do not know the words."""
    from .. import index

    from .. import vectors

    query = (args.get("query") or args.get("pattern") or "").strip()
    if not query:
        raise ToolError("search_workspace requires 'query'")
    index.refresh()

    # Words and meaning, fused, where an embedding model is installed; words
    # alone otherwise. The reply says which, because "nothing matched" means
    # something different in each case.
    #
    # Run on its own loop in its own thread, always. This tool is called from
    # two places -- directly on the event loop for a lone call, and from a
    # worker thread when several tools run at once -- and branching on which
    # would have meant the vector half quietly not happening in one of them.
    found = _run_async(vectors.hybrid_search(query))

    hits = found["results"]
    if not hits:
        return {"query": query, "matches": [], "method": found["method"],
                "note": "nothing in the workspace matched; try search_content for "
                        "an exact string"}
    return {"query": query, "count": len(hits), "method": found["method"],
            "note": found.get("note", ""), "matches": hits}


def view_image(args: dict) -> dict:
    """Look at an image in the workspace.

    A tool result is text, so this cannot itself show the model anything. What
    it does is name the file; the harness attaches it to the next request, and
    the model sees it then. Splitting it that way keeps the tool honest about
    what it did rather than pretending to return a picture.
    """
    from .. import vision

    target = resolve(args.get("path"))
    if not target.exists():
        raise ToolError(f"no such file: {rel(target)}")
    if not vision.is_image(target.name):
        raise ToolError(
            f"{rel(target)} is not an image. Use read_file for text files.")
    return {
        "path": rel(target),
        "bytes": target.stat().st_size,
        "attach": rel(target),
        "note": "the image is now in front of you; describe what it actually shows",
    }
