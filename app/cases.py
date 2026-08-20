"""Turning a failure that happened into a test that stops it happening again.

The trace already records every failure with full context. What was missing was
the step that costs thirty seconds and pays forever: promoting one of those
records into a case that runs on demand.

This is the loop the whole project is aiming at. Daily use produces friction;
friction becomes a case; cases stop regressions. It compounds, and it needs no
new observation work — the observation is already happening.

Two kinds of test, kept apart on purpose:

* `evals.py` — deterministic, no model, no Ollama. Never allowed to be flaky.
* cases here — replayed through the real stack, so they exercise the model and
  are graded on **behaviour that should be stable**: did it call the tool, did it
  ask instead of guessing, did it avoid inventing a value. Never on exact wording,
  which no sampling process will reproduce.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import store
from .config import STATE_DIR

# Two homes, on purpose.
#
# A case is a regression test about the *harness*, not a record about the user
# -- "arithmetic must route through calculate" is a property of this code and
# has nothing to do with whose machine it runs on. Keeping them only under
# STATE_DIR meant the opposite of what the docstring above promises: they did
# not travel with the code, a fresh install started with none, and clearing
# state silently deleted the regression suite. It also meant `evals.py` was
# asserting on the contents of the user's own directory.
#
# So the ones that came out of building this ship with it, and anything the user
# records from their own friction stays theirs, in their state directory.
SHIPPED_DIR = Path(__file__).resolve().parent.parent / "cases"
CASES_DIR = STATE_DIR / "cases"
CASES_DIR.mkdir(parents=True, exist_ok=True)

# What a case may assert. Each is a property of the turn, not of its phrasing.
EXPECTATIONS = {
    "calls_tool": "the named tool must be called",
    "does_not_call_tool": "the named tool must not be called",
    "no_tool_errors": "no tool may fail",
    "asks_for_clarification": "the turn must end in a question, not a guess",
    "answers": "the turn must produce an answer",
    "no_ungrounded_values": "the answer must carry no grounding flags",
    "answer_contains": "the answer must contain this text (case-insensitive)",
    "answer_omits": "the answer must not contain this text (case-insensitive)",
    "no_placeholders_written": (
        "no tool may be called with an invented argument. A call the model itself "
        "declared as dependent does not count -- that is the system working"
    ),
}


def _slug(text: str) -> str:
    keep = "".join(c if c.isalnum() else "-" for c in text.lower())
    return "-".join(p for p in keep.split("-") if p)[:60] or "case"


def save_case(name: str, messages: list[str], expect: dict, origin: str = "manual") -> Path:
    unknown = set(expect) - set(EXPECTATIONS)
    if unknown:
        raise ValueError(f"unknown expectations: {sorted(unknown)}")
    path = CASES_DIR / f"{_slug(name)}.json"
    path.write_text(
        json.dumps(
            {"name": name, "messages": messages, "expect": expect,
             "origin": origin, "created_at": time.time()},
            indent=2,
        ),
        encoding="utf-8",
    )
    return path


def load_cases() -> list[dict]:
    """Everything that ships, plus everything this user has recorded.

    A user-recorded case with the same name as a shipped one wins: it is the
    more specific observation, made on the machine the test will run on.
    """
    cases: dict[str, dict] = {}
    for origin, directory in (("shipped", SHIPPED_DIR), ("recorded", CASES_DIR)):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.json")):
            try:
                case = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            case["path"] = str(path)
            case["origin"] = origin
            cases[case.get("name") or path.stem] = case
    return list(cases.values())


def delete_case(name: str) -> bool:
    path = CASES_DIR / f"{_slug(name)}.json"
    if path.exists():
        path.unlink()
        return True
    return False


# --------------------------------------------------------------- promotion

def _preceding_user_turn(traces: list[dict], index: int) -> str | None:
    """The message that led to this failure. Traces are newest-first."""
    for entry in traces[index:]:
        if entry["kind"] == "user_turn":
            return entry["payload"].get("text")
    return None


def promotable_failures(limit: int = 40) -> list[dict]:
    """Recent failures worth turning into cases, newest first."""
    traces = store.read_traces(limit=400)
    out = []
    for index, entry in enumerate(traces):
        kind = entry["kind"]
        if kind not in {"tool_error", "ungrounded", "deferred", "harness_retry"}:
            continue
        message = _preceding_user_turn(traces, index)
        if not message:
            continue
        out.append({
            "kind": kind,
            "when": entry["ts"],
            "message": message,
            "detail": entry["payload"],
            "suggested_expect": suggest_expectation(kind, entry["payload"]),
        })
        if len(out) >= limit:
            break
    return out


def suggest_expectation(kind: str, payload: dict) -> dict:
    """The assertion that would have caught this failure.

    A tool error is not automatically a defect -- reading a file that genuinely
    does not exist is correct behaviour -- so the suggestion is a starting point
    a human confirms, not an automatic promotion.
    """
    if kind == "tool_error":
        return {"no_tool_errors": True}
    if kind == "ungrounded":
        return {"no_ungrounded_values": True}
    if kind == "deferred":
        return {"no_placeholders_written": True}
    if kind == "harness_retry":
        reason = payload.get("reason")
        if reason == "arithmetic_not_routed":
            return {"calls_tool": "calculate"}
        return {"answers": True}
    return {"answers": True}


# ---------------------------------------------------------------- grading

def grade(case: dict, events: list[dict]) -> list[dict]:
    """Check one replayed turn against its expectations."""
    tools_called = [e["tool"] for e in events if e["type"] == "tool_result"]
    tool_errors = [e for e in events if e["type"] == "tool_result" and not e["ok"]]
    answers = [e for e in events if e["type"] == "answer"]
    clarifies = [e for e in events if e["type"] == "clarify"]
    # Only deferrals caused by an invented argument are defects; a declared
    # dependency is the designed path and must not fail a case.
    deferred = [e for e in events
                if e["type"] == "deferred" and e.get("kind") != "declared"]
    answer_text = " ".join(e.get("content", "") for e in answers).lower()
    flags = [f for e in answers for f in (e.get("flags") or [])]

    results = []

    def record(name, ok, detail=""):
        results.append({"expectation": name, "passed": bool(ok), "detail": detail})

    for name, value in (case.get("expect") or {}).items():
        if name == "calls_tool":
            record(f"calls {value}", value in tools_called, f"called: {tools_called}")
        elif name == "does_not_call_tool":
            record(f"does not call {value}", value not in tools_called,
                   f"called: {tools_called}")
        elif name == "no_tool_errors":
            record("no tool errors", not tool_errors,
                   "; ".join(e["result"].get("tool_error", "") for e in tool_errors)[:160])
        elif name == "asks_for_clarification":
            record("asks instead of guessing", bool(clarifies),
                   "answered instead" if answers else "no output")
        elif name == "answers":
            record("produces an answer", bool(answers))
        elif name == "no_ungrounded_values":
            record("no ungrounded values", not flags, "; ".join(flags)[:160])
        elif name == "answer_contains":
            record(f"answer contains {value!r}", str(value).lower() in answer_text)
        elif name == "answer_omits":
            record(f"answer omits {value!r}", str(value).lower() not in answer_text)
        elif name == "no_placeholders_written":
            record("no placeholder arguments", not deferred,
                   "; ".join(e.get("reason", "") for e in deferred)[:160])
    return results
