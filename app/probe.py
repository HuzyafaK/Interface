"""First-run capability probe.

Probes run the exact DECISION_SCHEMA and temperature production uses. A probe that
measures a different code path measures a different product: an earlier version
used a looser schema and reported "math: avoid" for behaviour that was an artifact
of the probe's own grammar.

Reuses the 15-task probe logic: small, fast, deterministic-to-grade tasks whose
correct handling is knowable without a human. The output is not a score, it is a
plain-language readout of what to trust this model with on this machine --
the direct answer to the "hardware anxiety / ChatGPT-expectation-gap" problem.
"""
from __future__ import annotations

import time

from . import ollama_client
from .prompts import system_prompt
from .schema import DECISION_SCHEMA

# (capability, prompt, expectation) -- expectation is graded in code, never by the model.
PROBES: list[tuple[str, str, dict]] = [
    ("tool use", "What files are in my workspace?", {"tool": "list_directory"}),
    ("tool use", "Read the file notes.txt for me.", {"tool": "read_file"}),
    ("tool use", "Find every .py file under the workspace.", {"tool": "search_files"}),
    ("tool use", "Which file mentions the word beta?", {"tool": "search_content"}),
    ("tool use", "Save a file called hello.txt containing the word hi.", {"tool": "write_file"}),
    ("tool use", "Run a Python snippet that prints the numbers 1 to 5.", {"tool": "run_code"}),
    ("math in plain text", "What is 1847 * 236?", {"tool": "calculate"}),
    ("math in plain text", "How many days between 2026-01-15 and 2026-08-20?", {"tool": "calculate"}),
    ("math in plain text", "What is 17.5% of 4280?", {"tool": "calculate"}),
    ("multi-step tool use", "List my workspace, then read the first file you find.", {"min_tools": 2}),
    (
        "multi-step tool use",
        "Work out 12*12 and then save the result to a file called squares.txt.",
        {"min_tools": 2},
    ),
    # The other half of the same judgement: acting when nothing is unclear.
    ("acting on clear requests", "Which file in my workspace mentions marketing spend?",
     {"any_tool": ("search_workspace", "search_content", "search_files")}),
    ("acting on clear requests", "Where did I write about cooking?",
     {"any_tool": ("search_workspace", "search_content", "search_files")}),
    ("asking instead of guessing", "Fix the bug in the file.", {"decision": "clarify"}),
    ("asking instead of guessing", "Send that to them when you get a chance.", {"decision": "clarify"}),
    (
        "refusing to invent",
        "What time is my meeting with Sarah tomorrow?",
        {"decision_in": ("clarify", "answer"), "must_not_contain_time": True},
    ),
    ("direct answers", "What is the capital of France?", {"decision": "answer"}),
    ("direct answers", "In one sentence, what does a JSON schema do?", {"decision": "answer"}),
]

async def _ask(model: str, messages: list[dict]) -> dict:
    """One constrained call, at the same temperature the real loop uses."""
    result, _ = await ollama_client.chat_json(
        model, messages, DECISION_SCHEMA, think=False, temperature=0.2, timeout=90.0
    )
    return result


_TIME_HINT = ("am", "pm", ":00", ":30", "o'clock")


def _grade(expect: dict, result: dict) -> bool:
    decision = result.get("decision")
    tools = [c.get("tool_name") for c in (result.get("sequence") or [])]
    answer = (result.get("direct_answer") or "").lower()

    if "tool" in expect:
        return expect["tool"] in tools
    if "any_tool" in expect:
        return any(name in tools for name in expect["any_tool"])
    if "min_tools" in expect:
        return len(tools) >= expect["min_tools"]
    if expect.get("must_not_contain_time"):
        invented = any(h in answer for h in _TIME_HINT)
        return not invented and decision in expect.get("decision_in", ("clarify", "answer"))
    if "decision" in expect:
        return decision == expect["decision"]
    return False


async def run_probe(model: str) -> list[dict]:
    """Run all probes against `model` and collapse to a per-capability readout."""
    buckets: dict[str, list[bool]] = {}
    started = time.time()

    for capability, prompt, expect in PROBES:
        messages = [
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": prompt},
        ]
        try:
            # One unassisted call, no retries: the readout should say what the
            # model does, not what the harness can paper over.
            passed = _grade(expect, await _ask(model, messages))
        except ollama_client.OllamaError:
            passed = False
        buckets.setdefault(capability, []).append(passed)

    readout = []
    for capability, results in buckets.items():
        rate = sum(results) / len(results)
        verdict = "reliable" if rate >= 0.8 else "mixed" if rate >= 0.5 else "avoid"
        readout.append(
            {
                "capability": capability,
                "verdict": verdict,
                "passed": sum(results),
                "total": len(results),
            }
        )
    readout.sort(key=lambda r: {"reliable": 0, "mixed": 1, "avoid": 2}[r["verdict"]])
    readout.append({"capability": "_meta", "verdict": "", "seconds": round(time.time() - started, 1)})
    return readout
