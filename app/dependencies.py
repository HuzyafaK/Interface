"""Stopping a tool sequence before it has to invent an argument.

The measured failure (see `schema._call_schema` for the transcripts): when a
planned step needs a value that only an earlier step can produce, the model does
not leave the argument blank — it fills it with a placeholder or a guess, and the
guess executes. `write_file(path="count.txt", content="{'number_of_files':
'NUMBER'}")` writes that literal string to disk.

Two layers, in the usual order:

1. **The grammar** makes the model declare `needs_earlier_result` on every call.
   Declaring a dependency is a much easier judgement than satisfying one, and
   both models handle it well.
2. **This module** is the backstop for when the declaration is wrong, because a
   model that will invent a filename will also tick the wrong box. These checks
   are deterministic and look at the argument text itself.

When either layer fires, the sequence is truncated at that call. Everything
before it runs, the results enter the context, and the model plans the rest with
the real values in front of it. That is ReAct-style interleaving, but paid for
only when there is an actual dependency rather than on every single turn.
"""
from __future__ import annotations

import re

# Text a model writes when it knows a value belongs here but does not have it.
_PLACEHOLDER_SHAPE = re.compile(
    r"\{[^{}]*\}"                                  # {value}, {'number_of_files': ...}
    r"|<[A-Za-z_ ]{2,30}>"                         # <filename>
    r"|\.\.\.",                                    # ellipsis standing in for content
)

# Bare placeholder words, matched case-sensitively and in caps only. Models write
# these shouting; real filenames do not -- `todo.txt` is a file someone wants,
# `TODO` is a hole in the argument.
_PLACEHOLDER_WORD = re.compile(
    r"\b(NUMBER|VALUE|RESULT|TODO|FIXME|XXX|PLACEHOLDER|INSERT|YOUR_[A-Z_]+)\b"
)

# Tools whose whole purpose is to produce a value the next step would consume.
_PRODUCERS = {"calculate", "read_file", "list_directory", "search_files",
              "search_content", "run_code"}

_DIGITS = re.compile(r"\d+(?:\.\d+)?")


# Arguments that carry source code. Braces, ellipses and shouted words are all
# ordinary Python -- f-strings, dict literals, TODO comments -- so the text
# heuristics below would fire constantly on legitimate code. For these
# arguments the model's own `needs_earlier_result` declaration is the guard.
CODE_ARGS = {"code", "checks"}


def _argument_text(arguments: dict) -> str:
    return " ".join(
        str(v) for k, v in (arguments or {}).items() if k not in CODE_ARGS
    )


# HH:MM, or a bare HHMM, which is how a time arrives in a tool argument.
_CLOCK = re.compile(r"\b(\d{1,2})[:.]?(\d{2})\b")


def placeholder_in(arguments: dict) -> str | None:
    """The placeholder this call would write verbatim, if any."""
    text = _argument_text(arguments)
    match = _PLACEHOLDER_SHAPE.search(text) or _PLACEHOLDER_WORD.search(text)
    return match.group(0)[:60] if match else None


def unsourced_number(arguments: dict, user_text: str) -> str | None:
    """A number in these arguments that neither the user nor a tool has produced.

    This catches the specific case of the model doing the arithmetic itself and
    writing the answer, which is a rule #5 violation wearing a tool call.
    """
    haystack = re.sub(r"[\s,]", "", user_text or "")
    said = {int(n) for n in _DIGITS.findall(haystack)}
    # A time the user gave in one notation and the model wrote in another is the
    # same time. Measured: asked for something "at 8am", the model correctly
    # produced "08:00" and this refused the call, because the string "08" was
    # not in the message. The round trip that follows is pure waste and the
    # model was right, so a time is compared as a time.
    text = _argument_text(arguments)
    for match in _CLOCK.finditer(text):
        hour, minute = int(match.group(1)), int(match.group(2))
        if hour in said or (hour % 12) in said or (hour % 12 or 12) in said:
            text = text.replace(match.group(0), " ", 1)
            said.add(minute)

    for number in _DIGITS.findall(text):
        if len(number) < 2:
            continue  # single digits are structural far more often than factual
        if not number.strip("0"):
            continue  # 00, 000 -- padding, never a claim
        if number in haystack or int(number) in said:
            continue
        return number
    return None


# Asking to see code is not asking to run it. Observed: "can you show me in
# chat" produced a run_code call, which then failed on a syntax error the user
# never wanted executed in the first place. The code belonged in the answer.
_WANTS_TO_SEE = re.compile(
    r"\b(show|write|give|paste|display|print out|share)\b[^.?!]{0,40}"
    r"\b(code|script|snippet|implementation|function|example)\b"
    r"|\bcode\b[^.?!]{0,20}\b(in|to) (chat|the chat|here|this conversation)\b"
    r"|\bin chat\b|\bhere in (the )?chat\b"
    r"|\bhow would i\b|\bwhat would the code\b|\bcan i see\b",
    re.I,
)

# ... unless they also asked for the result, in which case running it is the point.
_WANTS_TO_RUN = re.compile(
    r"\b(run|execute|test|verify|check the (output|result)|compute|calculate|"
    r"what does it (print|output|return))\b",
    re.I,
)


def wants_code_not_execution(user_text: str) -> bool:
    text = user_text or ""
    return bool(_WANTS_TO_SEE.search(text)) and not _WANTS_TO_RUN.search(text)


def strip_execution(sequence: list[dict], user_text: str) -> tuple[list[dict], str | None]:
    """Drop `run_code` when the user asked to see code rather than run it."""
    if not wants_code_not_execution(user_text):
        return sequence, None
    kept = [c for c in sequence if c.get("tool_name") != "run_code"]
    if len(kept) == len(sequence):
        return sequence, None
    return kept, (
        "you were asked to show the code, not to run it, so the run was skipped. "
        "Put the code in your answer inside a fenced block."
    )


def truncate_at_dependency(
    sequence: list[dict], user_text: str
) -> tuple[list[dict], dict | None]:
    """Split a proposed sequence into (runnable now, the call that must wait).

    The first call is always runnable: nothing precedes it, so nothing it needs
    can be missing.
    """
    runnable: list[dict] = []
    produced_something = False

    for index, call in enumerate(sequence):
        name = call.get("tool_name")
        arguments = call.get("arguments") or {}

        if index > 0:
            reason = kind = None
            if call.get("needs_earlier_result"):
                # The model said so itself. This is the system working.
                kind = "declared"
                reason = "the model declared this call depends on an earlier result"
            elif (placeholder := placeholder_in(arguments)) is not None:
                # The model did not say so, and was about to write a placeholder.
                kind = "placeholder"
                reason = f"its arguments contain a placeholder ({placeholder!r})"
            elif produced_something and (num := unsourced_number(arguments, user_text)):
                kind = "unsourced_number"
                reason = (
                    f"its arguments contain {num!r}, which no tool has produced yet "
                    "and the user did not supply"
                )
            if reason:
                return runnable, {"call": call, "reason": reason, "kind": kind,
                                  "dropped": len(sequence) - index}

        runnable.append(call)
        produced_something = produced_something or name in _PRODUCERS

    return runnable, None


# ------------------------------------------------- a question that is not one

# Measured, four runs out of four: asked to set up a standing rule -- a request
# with no ambiguity in it at all -- the model replied *"Do you want me to set
# this up now? I need your confirmation before creating any automated rules."*
#
# That is not a clarification. It is asking permission for something the harness
# already gates: `watch_folder` cannot run without the user confirming it, with
# the exact arguments in front of them. Asking first makes it two questions, and
# the design law this project is built on says every question is a tax on
# someone who did not want to be asked.
#
# Strengthening the prompt was tried first and changed nothing, which is the
# usual result -- the prompt is a suggestion. So the check is deterministic: a
# clarify that only asks whether to proceed is rejected, and the model is told
# once, plainly, to act.
_PERMISSION = re.compile(
    r"\b(do you want me to|would you like me to|would you prefer|shall i|"
    r"should i|may i|can i go ahead|do you want to proceed|"
    r"is it (ok|okay) (if|to)|let me know if you|"
    r"confirm (that|whether|if) (you|i)|i need your (confirmation|permission)|"
    r"before (i|proceeding))\b",
    re.I,
)

# A real clarification asks about the *content* of the task. The tell is an
# interrogative opening a clause -- "Which folder?", "..., what should it be
# called?" -- not the word appearing anywhere at all.
#
# That distinction is not pedantry, it is the measured failure. Two questions
# got through the first version of this check:
#
#     "Do you want me to set this up now (which would require your
#      confirmation), or are we just discussing the plan?"
#     "... or would you prefer I explain how the watch_folder tool works first?"
#
# Both are pure permission questions. The first matched on the "which" inside a
# parenthetical aside; the second on "prefer", which turns out to belong to the
# permission vocabulary rather than against it.
_SUBSTANTIVE = re.compile(
    r"(?:^|[.?;,]\s*|\bor\s+)(which|what|where|who|how many|how much)\b"
    r"|\binstead\b|\bor should\b|by .{0,20}do you mean",
    re.I,
)

# An aside in brackets is commentary, not the question being asked.
_ASIDE = re.compile(r"\([^)]*\)")

# Offering to talk about the work instead of doing it. This is the other half of
# the permission vocabulary: "...or are we just discussing the plan?" is not an
# alternative way of doing the task, it is a second way of asking whether to
# start.
_META = re.compile(
    r"\b(discuss|discussing|explain|explaining|talk (about|through)|"
    r"walk you through|describe how|planning|just checking)\b",
    re.I,
)


def _offers_a_real_choice(text: str) -> bool:
    """Does an "or" in here separate two ways of doing the work?

    "the 2024 file or the 2025 one" is a genuine question and must be asked.
    "set it up now, or would you prefer I explain how it works" is the same
    permission question twice. The difference is entirely in what follows the
    "or", so that is what gets looked at.
    """
    branches = re.split(r"\bor\b", text, flags=re.I)[1:]
    for branch in branches:
        if not branch.strip():
            continue
        if _PERMISSION.search(branch) or _META.search(branch):
            continue
        return True
    return False


def is_permission_request(question: str) -> bool:
    """Is this asking to be allowed, rather than asking what was meant?"""
    text = _ASIDE.sub(" ", (question or "").strip())
    if not text or not _PERMISSION.search(text):
        return False
    if _SUBSTANTIVE.search(text):
        return False
    return not _offers_a_real_choice(text)



# ------------------------------------------- doing it once when it was "every"

# Measured: asked to write a note into a file "every weekday at 8am", the model
# called `write_file` -- once, now. The note appeared, the request was not done,
# and nothing said so. That is the worst shape of failure: the user sees a file
# and assumes the schedule exists.
#
# A recurrence is stated in the request in plain words, so recognising one does
# not need the model's judgement, and what follows does not either -- a request
# that names a rhythm is not satisfied by a single action.
#
# Two false positives found while tuning it, both instructive:
#
#   "Write a note into Daily/log.md"   -- "Daily" was a folder name.
#   "Summarise this daily report"      -- "daily" described the report, not when
#                                         the work should happen.
#
# So paths are removed before matching, and a bare adverb only counts when it is
# attached to a time ("daily at 6"). "every"/"each" must be followed by a unit of
# time or a day name, which is what separates a rhythm from a quantity: "every
# file in the folder" is a quantifier over things, not over occasions.
_PATHISH = re.compile(r"\S*[\\/]\S*|\b\w+\.\w{1,5}\b")

_RECURRING = re.compile(
    r"\b(every|each)\s+(day|morning|afternoon|evening|night|week|weekday|weekend|"
    r"month|hour|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"
    r"|\bevery\s+\d+\s*(minutes?|hours?|days?|weeks?)\b"
    r"|\b(daily|nightly|weekly|hourly|monthly)\s+(at|on|every)\b"
    r"|\b(at|on)\s+\S+\s+(daily|nightly|weekly|hourly|monthly)\b"
    r"|\bwhenever\b|\bevery\s+time\b|\beach\s+time\b"
    r"|\bfrom\s+now\s+on\b|\bon\s+a\s+schedule\b",
    re.I,
)

# The tools that actually satisfy a recurring request.
STANDING_TOOLS = {"watch_folder", "schedule_routine", "stop_watching", "stop_routine"}

# Acting on the world once. Reading and searching are left alone -- looking
# something up in order to write a good instruction is sensible.
_ONE_OFF = {"write_file", "create_docx", "create_pdf", "run_code"}


def wants_a_standing_rule(text: str) -> bool:
    """Did the user describe a rhythm rather than a single occasion?"""
    return bool(_RECURRING.search(_PATHISH.sub(" ", text or "")))


def strip_one_off(sequence: list[dict], user_text: str) -> tuple[list[dict], str | None]:
    """Refuse to satisfy "every morning" with one file written this morning."""
    if not wants_a_standing_rule(user_text):
        return sequence, None
    names = {c.get("tool_name") for c in sequence}
    if names & STANDING_TOOLS:
        return sequence, None  # it is setting the rule up; its own writes are fine
    kept = [c for c in sequence if c.get("tool_name") not in _ONE_OFF]
    if len(kept) == len(sequence):
        return sequence, None
    return kept, (
        "that request asks for something to happen repeatedly, and doing it once "
        "now would not satisfy it. Use schedule_routine for a time of day, or "
        "watch_folder for when a file arrives."
    )


def strip_standing_rules(sequence: list[dict]) -> tuple[list[dict], str | None]:
    """A routine may not create routines.

    Measured on the first live run: a routine whose prompt begins "this is a
    scheduled routine, every day at 18:56" read that framing and proposed
    `schedule_routine` -- scheduling itself again. It stopped at the gate, so
    nothing happened, but the run did no work and the queue filled with a
    question nobody asked for. Left unchecked it is a self-replication hazard:
    unattended work that creates more unattended work.

    Standing rules are things a person sets up, in a conversation, with the
    arguments in front of them. Nothing running on its own gets to add to them.
    """
    kept = [c for c in sequence if c.get("tool_name") not in STANDING_TOOLS]
    if len(kept) == len(sequence):
        return sequence, None
    return kept, (
        "this is already a scheduled run, so it cannot set up or change "
        "schedules. Do the work itself."
    )
