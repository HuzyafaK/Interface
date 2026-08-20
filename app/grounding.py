"""Grounding check: does this answer contain values nothing gave it?

Two stages, cheap first. The ordering is the point — an LLM audit is the last
resort, not the mechanism:

1. **Deterministic extraction.** Pull every hard value out of the draft — numbers,
   dates, times, paths, filenames, quoted strings — and test each for membership
   in the union of the user's own words and the tool results. Membership is a set
   operation. It cannot itself hallucinate, it costs microseconds, and it is the
   same answer every time.
2. **A named-risk LLM audit**, run only on what survives stage 1, and only when
   something survives. Validated finding #6: a model cannot self-audit against
   "double check your response", but it can answer "is this specific value
   invented?" — so it is asked exactly that, about specific values.

Stage 1 does the work; stage 2 catches invented *relationships* between values
that are individually present. Most answers never reach stage 2.
"""
from __future__ import annotations

import re

# Hard values: things that are either right or wrong, never a matter of phrasing.
_PATTERNS = {
    "time": re.compile(r"\b\d{1,2}:\d{2}\s*(?:am|pm)?\b|\b\d{1,2}\s*(?:am|pm)\b", re.I),
    "date": re.compile(
        r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
        r"|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}\b",
        re.I,
    ),
    "number": re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w])"),
    # Only real file extensions. Matching any short suffix meant `np.ones` and
    # `X.shape` were read as filenames, and an answer containing ordinary Python
    # came back decorated with warnings about files that were never mentioned.
    "path": re.compile(
        r"\b[\w./\\:-]+\.(?:txt|md|markdown|rst|log|csv|tsv|json|ya?ml|toml|ini|cfg"
        r"|py|js|mjs|ts|tsx|jsx|html?|css|scss|sql|sh|bat|ps1|java|c|h|cpp|hpp|cs|go"
        r"|rs|rb|php|swift|kt|xml|svg|tex|pdf|docx?|xlsx?|pptx?|png|jpe?g|gif|webp"
        r"|zip|tar|gz)\b",
        re.I,
    ),
}

# Text the user is meant to read as code, not as claims about their machine.
# `X.shape` inside a snippet is syntax; the checker has no business auditing it.
_CODE_REGIONS = re.compile(r"```.*?```|`[^`\n]+`", re.S)

# Small numbers are structural far more often than factual: list positions,
# "three tips", "two columns", a step count. Flagging them produced warnings like
# "Unverified values in this answer: number: 1", which is noise, and noise is
# worse than nothing — it teaches people to ignore the warning that matters.
#
# A fabricated figure that changes a decision is essentially never a single
# digit, so anything under three digits is left alone.
_MIN_SIGNIFICANT_DIGITS = 3


def _normalise(text: str) -> str:
    return re.sub(r"[\s,]+", "", text.lower())


def _basenames(text: str) -> set[str]:
    """Filenames mentioned anywhere, without their directories.

    A tool reports `comparison_table.docx`; the answer then says
    `C:\\Users\\you\\AssistantWorkspace\\comparison_table.docx`. Those are the
    same file, and flagging the second as unverified because the first was
    written differently is the check misunderstanding its own evidence.
    """
    return {
        part.rsplit("/", 1)[-1].rsplit("\\", 1)[-1].lower()
        for part in re.findall(r"[\w./\\:-]+\.[A-Za-z]{1,5}", text)
    }


def strip_code(text: str) -> str:
    """Blank out code spans and blocks, keeping every character position.

    Replacing rather than deleting means the offsets the span scanner reports
    still line up with the original text.
    """
    return _CODE_REGIONS.sub(lambda m: " " * len(m.group(0)), text or "")


def _spans(text: str) -> list[tuple[str, str, int, int]]:
    """Every hard value with its position, richest kind first.

    Order matters: "2:30 pm" is one time, not a time plus the number 30. Claiming
    both would put a phantom on the flag list and teach the user to ignore it.
    """
    found: list[tuple[str, str, int, int]] = []
    claimed: list[tuple[int, int]] = []
    for kind in ("time", "date", "path", "number"):
        for m in _PATTERNS[kind].finditer(text):
            start, end = m.span()
            if any(start < c_end and end > c_start for c_start, c_end in claimed):
                continue  # already covered by a richer value
            claimed.append((start, end))
            found.append((kind, m.group(0), start, end))
    return found


def extract_values(text: str) -> list[tuple[str, str]]:
    return [(kind, value) for kind, value, _, _ in _spans(text)]


_NUMBER_IN_TEXT = re.compile(r"-?\d+(?:\.\d+)?")


def _rounds_to(text: str, sources: str) -> bool:
    """Is this number a rounding of one that really is in the sources?

    Measured: a query returned an average of 106.68958333, the answer said
    106.69, and the check called it invented. It was not -- it was correct, and
    a warning about a correctly rounded figure is exactly the kind that teaches
    people to ignore warnings.

    Rounding is a deterministic relationship, so this stays in code rather than
    being handed to the model to adjudicate.
    """
    if "." not in text:
        return False
    try:
        places = len(text.split(".", 1)[1])
        value = float(text.replace(",", ""))
    except ValueError:
        return False
    # Only a presentational rounding counts. Two decimals from a long float is a
    # rewording; "about 5000" from 5024 is a claim, and stays a claim.
    if places > 6:
        return False
    for match in _NUMBER_IN_TEXT.finditer(sources):
        try:
            candidate = float(match.group(0))
        except ValueError:
            continue
        if round(candidate, places) == value and candidate != value:
            return True
    return False


def ungrounded_values(answer: str, sources: str) -> list[str]:
    """Values present in `answer` that appear nowhere in `sources`.

    Tuned hard towards silence. A false warning costs more than a missed one:
    the point of the flag is that it means something, and a check that cries
    about the number 1 or about a path written with its full directory is a
    check people learn to scroll past.
    """
    haystack = _normalise(sources)
    known_files = _basenames(sources)
    found: list[str] = []
    seen: set[str] = set()

    # Code the user asked to see is not a set of claims about their machine.
    for kind, value in extract_values(strip_code(answer)):
        text = str(value).strip()

        if kind == "number":
            digits = re.sub(r"\D", "", text)
            if len(digits) < _MIN_SIGNIFICANT_DIGITS:
                continue

        if kind == "path":
            # The same file, written with or without its directory, is the same
            # file. Compare what actually identifies it.
            base = text.rsplit("/", 1)[-1].rsplit("\\", 1)[-1].lower()
            if base in known_files:
                continue

        needle = _normalise(text)
        if not needle or needle in haystack:
            continue

        # A number may be phrased differently than it was sourced (1,200 vs 1200
        # vs 1200.0); _normalise covers separators, this covers trailing zeros.
        if kind == "number":
            bare = needle.rstrip("0").rstrip(".")
            if bare and bare in haystack:
                continue
            if _rounds_to(text, sources):
                continue

        label = f"{kind}: {value}"
        if label not in seen:
            seen.add(label)
            found.append(label)
    return found
