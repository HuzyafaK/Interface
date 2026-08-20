"""Reading a JSON string field while it is still being written.

Streaming and constrained decoding are usually presented as a trade-off: the
model emits JSON, so nothing is readable until the closing brace. That is a
parser limitation, not a format one. The tokens arrive in order, and the answer
text is a string literal inside them — it can be read as it grows.

This scanner walks a partial JSON document looking for one named field and
returns whatever of its string value has arrived, correctly unescaped, with any
half-written escape sequence held back until the next chunk completes it.

Deliberately not a JSON parser. It does not validate, it does not build objects,
and it never raises on malformed input — a stream in progress *is* malformed, and
that is the normal case here. The real parse still happens once at the end.
"""
from __future__ import annotations

_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f",
            "n": "\n", "r": "\r", "t": "\t"}


def _find_key(text: str, key: str) -> int:
    """Index just past the opening quote of `key`'s string value, or -1.

    Scans rather than searching so that a `"direct_answer"` appearing *inside*
    another string value cannot be mistaken for the real field.
    """
    needle = f'"{key}"'
    position = 0
    in_string = False
    escaped = False

    while position < len(text):
        char = text[position]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            position += 1
            continue
        if char == '"':
            if text.startswith(needle, position):
                cursor = position + len(needle)
                while cursor < len(text) and text[cursor] in " \t\r\n":
                    cursor += 1
                if cursor < len(text) and text[cursor] == ":":
                    cursor += 1
                    while cursor < len(text) and text[cursor] in " \t\r\n":
                        cursor += 1
                    if cursor < len(text) and text[cursor] == '"':
                        return cursor + 1
                    return -1  # value is not a string (or has not arrived yet)
                position = cursor
                continue
            in_string = True
        position += 1
    return -1


def extract_string(text: str, key: str) -> str | None:
    """As much of `key`'s string value as has arrived. None if it has not started."""
    start = _find_key(text, key)
    if start < 0:
        return None

    out: list[str] = []
    position = start
    while position < len(text):
        char = text[position]
        if char == "\\":
            if position + 1 >= len(text):
                break  # escape split across chunks: wait for the rest
            following = text[position + 1]
            if following == "u":
                if position + 6 > len(text):
                    break
                try:
                    out.append(chr(int(text[position + 2:position + 6], 16)))
                except ValueError:
                    out.append(text[position + 2:position + 6])
                position += 6
                continue
            out.append(_ESCAPES.get(following, following))
            position += 2
            continue
        if char == '"':
            break  # value complete
        out.append(char)
        position += 1
    return "".join(out)


def extract_field(text: str, key: str) -> str | None:
    """A bare (unquoted) value such as an enum, once it is fully written."""
    marker = f'"{key}"'
    index = text.find(marker)
    if index < 0:
        return None
    cursor = index + len(marker)
    while cursor < len(text) and text[cursor] in " \t\r\n:":
        cursor += 1
    if cursor >= len(text):
        return None
    if text[cursor] == '"':
        end = text.find('"', cursor + 1)
        return text[cursor + 1:end] if end > 0 else None
    end = cursor
    while end < len(text) and text[end] not in ",}\r\n \t":
        end += 1
    return text[cursor:end] or None
