"""Durable memory, shared across every conversation.

Compaction forgets; memory distils. The transcript is a log — it should be
evictable. What the assistant has learned about *you* should not be, and should
not be trapped in whichever chat window happened to be open when you said it.

Two ways a fact gets in, and the distinction matters:

* **Explicit** — you said "remember that ...". Written verbatim, no model
  involved. It cannot be garbled because nothing interprets it.
* **Corrections** — you told the assistant it was wrong about something. These
  are the highest-value facts in the system and the ones a transcript loses
  first, so they are captured deliberately.

Deliberately NOT here: an LLM pass that summarises every conversation into
"memories". That produces a slowly drifting pile of half-true statements which
are then injected into every future prompt, and the failure is invisible because
nobody re-reads it. Memory is written from evidence, or it is not written.
"""
from __future__ import annotations

import re

from . import store

MAX_INJECTED = 12

# "Remember that ..." is an instruction. "Give me a markdown note ..." is not,
# and reading the noun as the verb stored "with a heading, two bullets and a
# tiny python snippet" as a durable fact about the user.
#
# Two guards: the phrase must open a clause rather than sit inside one, and bare
# "note" is gone — it is a noun far more often than an imperative, and the cost
# of a wrong memory (repeated into every future conversation) is much higher
# than the cost of missing one.
_EXPLICIT = re.compile(
    r"(?:^|[.!?]\s+|\band\s+|,\s*)"
    r"(?:please\s+)?"
    r"(?:remember|keep in mind|don'?t forget|make a note|note down|"
    r"for future reference|bear in mind)\b"
    r"[:,]?\s+(?:that\s+)?(.{4,300})",
    re.I | re.S,
)
_PREFERENCE = re.compile(
    r"\b(?:i (?:prefer|always|usually|like|want)|please always|from now on|never)\b.{4,200}",
    re.I,
)
_CORRECTION = re.compile(
    r"\b(?:no,? (?:it'?s|that'?s|i)|actually,?|that'?s wrong|not (?:what i|quite)|"
    r"i said|wrong,)\b.{4,200}",
    re.I,
)


def _subject(fact: str) -> str:
    """A stable key, so a restated fact replaces rather than duplicates."""
    words = [w for w in re.findall(r"[a-z0-9]+", fact.lower()) if len(w) > 3]
    return " ".join(words[:6]) or fact.lower()[:60]


def capture(user_text: str, session_id: str) -> list[str]:
    """Extract durable facts from what the user just said. Evidence only."""
    captured: list[str] = []
    text = (user_text or "").strip()
    if not text:
        return captured

    if m := _EXPLICIT.search(text):
        fact = m.group(1).strip().rstrip(".")
        store.remember("explicit", _subject(fact), fact, source=session_id)
        captured.append(fact)
        return captured  # an explicit instruction is the whole message's point

    if m := _PREFERENCE.search(text):
        fact = m.group(0).strip().rstrip(".")
        store.remember("preference", _subject(fact), fact, source=session_id)
        captured.append(fact)

    if m := _CORRECTION.search(text):
        fact = m.group(0).strip().rstrip(".")
        store.remember("correction", _subject(fact), fact, source=session_id)
        captured.append(fact)

    return captured


def preamble() -> str:
    """The memory block injected into every conversation's system prompt."""
    facts = store.recall(MAX_INJECTED)
    if not facts:
        return ""
    lines = [f"- {f['fact']}" for f in facts]
    return (
        "\nThings this user has told you before, across other conversations. "
        "Treat them as true unless they contradict what they say now:\n"
        + "\n".join(lines)
        + "\n"
    )


def all_facts() -> list[dict]:
    return store.recall(200)


def forget(subject: str) -> int:
    return store.forget(subject)
