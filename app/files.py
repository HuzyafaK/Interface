"""Files as objects you can open, preview and hand to the assistant.

Three problems this solves, all of them the same shape — a file being described
in words when it should be an object on screen:

1. **Created files were a path in a sentence.** "I saved it to
   C:\\Users\\...\\report.pdf" makes the user hunt for it. A file that exists
   should be a thing you can open.
2. **Generated pages were invisible.** The assistant can write an HTML page, and
   the only way to see it was to find it and double-click.
3. **Files could not come the other way.** Anything the user wanted the assistant
   to read had to already be in the workspace.

Everything here stays inside the workspace boundary. `fs_tools.resolve` is the
single gate for that, and it is used for every path on the way in and out.
"""
from __future__ import annotations

import mimetypes
import os
import platform
import subprocess

from .tools.fs_tools import ToolError, rel, resolve

# What the right-hand panel can show without help.
PREVIEWABLE = {
    ".html": "page", ".htm": "page", ".svg": "image",
    ".png": "image", ".jpg": "image", ".jpeg": "image", ".gif": "image",
    ".webp": "image", ".pdf": "pdf",
    ".md": "text", ".txt": "text", ".csv": "text", ".json": "text",
    ".py": "code", ".js": "code", ".ts": "code", ".css": "code", ".sql": "code",
    ".yaml": "text", ".yml": "text", ".toml": "text", ".ini": "text",
}

# Openable and recognisable, but not renderable in the panel. Naming the kind
# still beats calling a Word document a "file".
DOCUMENT_KINDS = {".docx": "document", ".doc": "document", ".xlsx": "spreadsheet",
                  ".xlsm": "spreadsheet", ".pptx": "slides", ".odt": "document"}

# Text this app can read directly. Anything else is described, never guessed at.
TEXT_SUFFIXES = {
    ".txt", ".md", ".markdown", ".rst", ".log", ".csv", ".tsv", ".json", ".yaml",
    ".yml", ".toml", ".ini", ".cfg", ".py", ".js", ".ts", ".tsx", ".jsx", ".html",
    ".htm", ".css", ".scss", ".sql", ".sh", ".bat", ".ps1", ".java", ".c", ".h",
    ".cpp", ".hpp", ".cs", ".go", ".rs", ".rb", ".php", ".swift", ".kt", ".xml",
    ".svg",
}

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_EXTRACT_CHARS = 40_000


def describe(path_text: str) -> dict:
    """What the UI needs to render a file as a card."""
    target = resolve(path_text)
    if not target.exists():
        raise ToolError(f"no such file: {rel(target)}")
    suffix = target.suffix.lower()
    return {
        "path": rel(target),
        "name": target.name,
        "bytes": target.stat().st_size,
        "kind": PREVIEWABLE.get(suffix) or DOCUMENT_KINDS.get(suffix, "file"),
        "previewable": suffix in PREVIEWABLE,
        "mime": mimetypes.guess_type(target.name)[0] or "application/octet-stream",
    }


def open_with_os(path_text: str) -> dict:
    """Hand the file to whatever the system uses for it.

    Deliberately narrow: it opens a file that already exists, inside the
    workspace, with the system's own default handler. It never chooses the
    program and never takes one as an argument.
    """
    target = resolve(path_text)
    if not target.exists():
        raise ToolError(f"no such file: {rel(target)}")

    system = platform.system()
    try:
        if system == "Windows":
            os.startfile(str(target))  # noqa: S606 - the OS picks the handler
        elif system == "Darwin":
            subprocess.run(["open", str(target)], check=True, timeout=15)
        else:
            subprocess.run(["xdg-open", str(target)], check=True, timeout=15)
    except Exception as exc:
        raise ToolError(f"could not open {rel(target)}: {exc}")
    return {"opened": rel(target)}


def extract_text(target) -> tuple[str, str]:
    """(text, note) for an uploaded file, or ("", why) when it cannot be read."""
    suffix = target.suffix.lower()

    if suffix in TEXT_SUFFIXES:
        try:
            return target.read_text(encoding="utf-8")[:MAX_EXTRACT_CHARS], ""
        except UnicodeDecodeError:
            return "", "the file is not valid UTF-8 text"

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            return "", ("this is a PDF and no PDF reader is installed "
                        "(pip install pypdf) — the file was saved but not read")
        try:
            reader = PdfReader(str(target))
            pages = [page.extract_text() or "" for page in reader.pages[:50]]
            text = "\n\n".join(pages).strip()
            return (text[:MAX_EXTRACT_CHARS],
                    "" if text else "the PDF has no extractable text layer")
        except Exception as exc:
            return "", f"the PDF could not be read: {exc}"

    if suffix == ".docx":
        try:
            from docx import Document
        except ImportError:
            return "", "python-docx is not installed, so the document was not read"
        try:
            doc = Document(str(target))
            parts = [p.text for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    parts.append(" | ".join(c.text.strip() for c in row.cells))
            return "\n".join(parts)[:MAX_EXTRACT_CHARS], ""
        except Exception as exc:
            return "", f"the document could not be read: {exc}"

    if suffix in {".xlsx", ".xlsm"}:
        try:
            from openpyxl import load_workbook
        except ImportError:
            return "", "openpyxl is not installed, so the spreadsheet was not read"
        try:
            book = load_workbook(str(target), read_only=True, data_only=True)
            lines = []
            for sheet in book.worksheets[:5]:
                lines.append(f"# sheet: {sheet.title}")
                for row in sheet.iter_rows(max_row=200, values_only=True):
                    if any(v is not None for v in row):
                        lines.append(" | ".join("" if v is None else str(v) for v in row))
            return "\n".join(lines)[:MAX_EXTRACT_CHARS], ""
        except Exception as exc:
            return "", f"the spreadsheet could not be read: {exc}"

    return "", f"{suffix or 'this file type'} cannot be read as text"


def save_upload(filename: str, data: bytes) -> dict:
    """Store an uploaded file in the workspace and read what can be read.

    The name is taken apart and rebuilt rather than trusted: an upload is the one
    path in this system that comes from outside it.
    """
    if len(data) > MAX_UPLOAD_BYTES:
        raise ToolError(
            f"that file is {len(data) / 2**20:.0f} MB; the limit is "
            f"{MAX_UPLOAD_BYTES // 2**20} MB")

    safe = os.path.basename(filename or "upload").replace("\\", "_").replace("/", "_")
    safe = "".join(c for c in safe if c.isalnum() or c in "._- ()") or "upload"
    target = resolve(safe)

    stem, suffix = target.stem, target.suffix
    counter = 1
    while target.exists():
        target = resolve(f"{stem} ({counter}){suffix}")
        counter += 1

    target.write_bytes(data)
    text, note = extract_text(target)
    return {
        **describe(rel(target)),
        "text": text,
        "note": note,
        "characters": len(text),
    }
