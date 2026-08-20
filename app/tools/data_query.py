"""Answering questions about a spreadsheet exactly, instead of plausibly.

The failure this removes: handed a CSV, the model reads it as a wall of text and
does the arithmetic in prose. It is confident, it is fast, and on anything past
a dozen rows it is wrong -- and *plausibly* wrong, which is the expensive kind.
Every measurement in this project says a 4B model cannot add a column of numbers
in its head, and no prompt fixes that. So it does not do the arithmetic. SQLite
does.

The design question was what the model should emit.

A bespoke JSON query shape -- `{select, where, group_by}` -- is tempting because
the grammar could constrain it. It was rejected: the model has never seen that
shape, whereas SQL is one of the most heavily represented languages in any
training set. Constraining the model to a dialect it does not know, in order to
avoid a dialect it does, buys syntax and pays in semantics.

So the model writes SQL, and the *engine* is what makes that safe -- not a regex
over the query string, which is the layer where SQL guards go to die:

* The data is loaded into a **private in-memory database**. There is nothing else
  in it to reach. The file on disk is read once and never opened again.
* SQLite's own **authorizer callback** vets every operation the statement wants
  to perform, as the statement is compiled. Anything that is not a read of the
  loaded table is refused by the engine. This is deterministic code, at the
  cheapest reliable layer, and it does not care how the query was spelled.
* A wrong column name comes back as an error that *names the real columns*, so
  the next attempt is informed rather than another guess.

Called without a query, the tool describes the table instead: columns, types,
row count, and a few real rows. That is the cheap first step, and it is what
makes the second one correct.
"""
from __future__ import annotations

import csv
import io
import re
import sqlite3
from pathlib import Path

from ..config import MAX_TOOL_RESULT_CHARS
from .fs_tools import ToolError, rel, resolve

# The table is always called this, whatever the file is called. A stable name is
# one less thing for the model to get wrong, and file names are not valid SQL
# identifiers often enough to matter.
TABLE = "data"

MAX_ROWS_RETURNED = 200
MAX_ROWS_LOADED = 500_000
SAMPLE_ROWS = 5

CSV_SUFFIXES = {".csv", ".tsv"}
EXCEL_SUFFIXES = {".xlsx", ".xlsm"}
SQLITE_SUFFIXES = {".db", ".sqlite", ".sqlite3"}


# ------------------------------------------------------------------ loading

def _clean_column(name: str, position: int) -> str:
    """A column name that is safe to write in SQL and still recognisable."""
    cleaned = re.sub(r"\W+", "_", str(name or "").strip()).strip("_").lower()
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"col_{position + 1}" if not cleaned else f"c_{cleaned}"
    return cleaned


def _unique(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for name in names:
        if name in seen:
            seen[name] += 1
            out.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 0
            out.append(name)
    return out


_NUMERIC = re.compile(r"^-?(\d{1,3}(,\d{3})*|\d+)(\.\d+)?$")


def _coerce(value):
    """Numbers stored as text cannot be summed. Currency and thousands
    separators are the usual reason a spreadsheet column looks numeric to a
    person and reads as text to a database."""
    if value is None or isinstance(value, (int, float)):
        return value
    text = str(value).strip()
    if not text:
        return None
    bare = text.replace(",", "").lstrip("$£€").strip()
    if bare.endswith("%"):
        bare = bare[:-1]
    if _NUMERIC.match(bare.replace(",", "")):
        try:
            return float(bare) if "." in bare else int(bare)
        except ValueError:
            return text
    return text


def _read_csv(path: Path) -> tuple[list[str], list[list]]:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ToolError(f"{rel(path)} is not text this tool can read")

    sample = text[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel_tab if path.suffix.lower() == ".tsv" else csv.excel

    rows = list(csv.reader(io.StringIO(text), dialect))
    rows = [r for r in rows if any(str(c).strip() for c in r)]
    if not rows:
        raise ToolError(f"{rel(path)} has no rows in it")
    header, body = rows[0], rows[1:]
    return header, body[:MAX_ROWS_LOADED]


def _read_excel(path: Path, sheet: str | None) -> tuple[list[str], list[list]]:
    try:
        from openpyxl import load_workbook
    except ImportError:
        raise ToolError("reading .xlsx needs openpyxl, which is not installed here")

    book = load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet:
            if sheet not in book.sheetnames:
                raise ToolError(
                    f"{rel(path)} has no sheet named {sheet!r}. It has: "
                    + ", ".join(book.sheetnames)
                )
            worksheet = book[sheet]
        else:
            worksheet = book[book.sheetnames[0]]
        rows = [list(r) for r in worksheet.iter_rows(values_only=True)]
    finally:
        book.close()

    rows = [r for r in rows if any(c is not None and str(c).strip() for c in r)]
    if not rows:
        raise ToolError(f"{rel(path)} has no rows in it")
    return [str(c) if c is not None else "" for c in rows[0]], rows[1:MAX_ROWS_LOADED + 1]


def _load(path: Path, sheet: str | None) -> tuple[sqlite3.Connection, list[str], int]:
    """Everything ends up in the same shape: one private database, one table."""
    suffix = path.suffix.lower()

    if suffix in SQLITE_SUFFIXES:
        # An existing database is opened read-only through a URI, so the file on
        # disk cannot be written even by a statement that tries.
        source = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        conn = sqlite3.connect(":memory:")
        source.backup(conn)
        source.close()
        names = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table','view')")]
        if not names:
            raise ToolError(f"{rel(path)} contains no tables")
        chosen = sheet if sheet in names else names[0]
        if chosen != TABLE:
            conn.execute(f'CREATE VIEW "{TABLE}" AS SELECT * FROM "{chosen}"')
        columns = [r[1] for r in conn.execute(f'PRAGMA table_info("{chosen}")')]
        rows = conn.execute(f'SELECT COUNT(*) FROM "{chosen}"').fetchone()[0]
        return conn, columns, rows

    if suffix in EXCEL_SUFFIXES:
        header, body = _read_excel(path, sheet)
    elif suffix in CSV_SUFFIXES or suffix in {".txt", ""}:
        header, body = _read_csv(path)
    else:
        raise ToolError(
            f"query_data cannot read {suffix or 'that file'}; it handles "
            ".csv, .tsv, .xlsx and SQLite databases"
        )

    columns = _unique([_clean_column(name, i) for i, name in enumerate(header)])
    conn = sqlite3.connect(":memory:")
    quoted = ", ".join(f'"{c}"' for c in columns)
    conn.execute(f'CREATE TABLE "{TABLE}" ({quoted})')
    marks = ", ".join("?" for _ in columns)
    width = len(columns)
    conn.executemany(
        f'INSERT INTO "{TABLE}" VALUES ({marks})',
        # Ragged rows are normal in exported spreadsheets; padding beats refusing.
        ([_coerce(v) for v in (list(r) + [None] * width)[:width]] for r in body),
    )
    conn.commit()
    return conn, columns, len(body)


# ------------------------------------------------------------ the safety layer

# What a question about a spreadsheet is allowed to do. Everything else -- and
# the list of everything else is long and grows with each SQLite release -- is
# refused by the engine rather than by us trying to enumerate it.
_ALLOWED = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}


def _authorizer(action, arg1, arg2, db_name, trigger):
    """SQLite asks this about every operation, while compiling the statement.

    Refusing here is categorically stronger than pattern-matching the query
    text: it is the engine reporting what the statement actually does, so
    comments, whitespace, casing and stacked statements are all irrelevant.
    """
    if action in _ALLOWED:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _describe(conn, columns, rows, path, sheet) -> dict:
    sample = []
    for row in conn.execute(f'SELECT * FROM "{TABLE}" LIMIT {SAMPLE_ROWS}'):
        sample.append(dict(zip(columns, row)))
    types = {}
    for column in columns:
        found = conn.execute(
            f'SELECT typeof("{column}") FROM "{TABLE}" '
            f'WHERE "{column}" IS NOT NULL LIMIT 1'
        ).fetchone()
        types[column] = found[0] if found else "empty"
    return {
        "path": rel(path),
        "sheet": sheet,
        "table": TABLE,
        "columns": columns,
        "column_types": types,
        "rows": rows,
        "sample": sample,
        "next_step": (
            f'Call query_data again with a SQL query against the table "{TABLE}", '
            f"for example: SELECT COUNT(*) FROM {TABLE}"
        ),
    }


def query_data(args: dict) -> dict:
    """Describe a table, or answer an exact question about it."""
    path = resolve(args.get("path"), for_write=False)
    if not path.exists():
        raise ToolError(f"{rel(path)} does not exist")
    sheet = (args.get("sheet") or "").strip() or None
    sql = (args.get("query") or "").strip()

    conn, columns, rows = _load(path, sheet)
    try:
        if not sql:
            return _describe(conn, columns, rows, path, sheet)

        conn.set_authorizer(_authorizer)
        try:
            cursor = conn.execute(sql)
        except sqlite3.DatabaseError as exc:
            message = str(exc)
            if "not authorized" in message.lower():
                raise ToolError(
                    "query_data answers questions about the data; it does not "
                    "change anything. Use a SELECT."
                )
            # The most common failure by far is a column that is not there, and
            # the fix is always the same: say what is.
            raise ToolError(
                f"that query did not run: {message}. The table is "
                f'"{TABLE}" and its columns are: {", ".join(columns)}'
            )

        names = [d[0] for d in (cursor.description or [])]
        fetched = cursor.fetchmany(MAX_ROWS_RETURNED + 1)
        truncated = len(fetched) > MAX_ROWS_RETURNED
        result = [dict(zip(names, r)) for r in fetched[:MAX_ROWS_RETURNED]]

        payload = {
            "path": rel(path),
            "query": sql,
            "columns": names,
            "row_count": len(result),
            "rows": result,
        }
        if truncated:
            payload["truncated"] = (
                f"only the first {MAX_ROWS_RETURNED} rows are shown; "
                "add a LIMIT or an aggregate to narrow it"
            )
        if not result:
            # An empty result is a real answer, and the guard in `harness.py`
            # would otherwise read this as a tool that produced nothing.
            payload["note"] = "the query ran and matched no rows"
        return payload
    finally:
        conn.set_authorizer(None)
        conn.close()


def needs_confirmation(args: dict) -> bool:
    """Never. It reads one file into memory and cannot write anything."""
    return False
