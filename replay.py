"""Replay promoted cases against the live stack.

    py replay.py              run every case
    py replay.py --list       show what is stored
    py replay.py <name>       run one

`evals.py` proves the machinery still holds. This proves the *product* still
behaves — it drives real turns through the real router, the real grammar and the
real model, so it catches the regressions a deterministic test cannot see: a
prompt edit that stops the model calling a tool, a routing change that sends
ambiguous work to the model that guesses.

Graded on behaviour, never on wording. Sampling makes exact text unrepeatable,
and a test that fails when the phrasing changes is a test people learn to ignore.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import cases, harness  # noqa: E402
from app.runtime import profile as profile_mod  # noqa: E402
from app import ollama_client  # noqa: E402


async def ensure_profiles() -> None:
    """The router needs measurements to route. Use the cache when it is valid."""
    if profile_mod._MEMO:
        return
    for entry in await ollama_client.installed_models():
        if entry["supports_tools"]:
            try:
                await profile_mod.get(entry["name"])
            except Exception as exc:
                print(f"  (could not profile {entry['name']}: {str(exc)[:80]})")


async def run_case(case: dict) -> dict:
    session = harness.Session(id=f"replay-{cases._slug(case['name'])}")
    harness.SESSIONS[session.id] = session
    events: list[dict] = []
    try:
        for message in case["messages"]:
            result = await harness.run_turn(session, message)
            events.extend(result["events"])
            if result["pending"]:
                # A gated action never executes in a replay: a regression test
                # must not be able to overwrite a file or run code.
                events.append({"type": "tool_result", "tool": result["pending"]["tool_name"],
                               "ok": True, "arguments": result["pending"]["arguments"],
                               "result": {"gated": "not executed during replay"}})
                session.pending = None
    finally:
        harness.SESSIONS.pop(session.id, None)
        from app import store
        store.delete_session(session.id)
    return {"case": case, "events": events, "results": cases.grade(case, events)}


async def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    stored = cases.load_cases()

    if "--list" in sys.argv:
        if not stored:
            print("No cases stored yet. Promote one from a real failure:")
            print("  POST /api/cases/promote   (or the Cases panel in the app)")
            return 0
        for case in stored:
            print(f"  {case['name']:44} {list(case['expect'])} [{case.get('origin')}]")
        return 0

    if args:
        stored = [c for c in stored if cases._slug(c["name"]) == cases._slug(args[0])]
    if not stored:
        print("No matching cases. Try --list.")
        return 0

    await ensure_profiles()

    failures = 0
    for case in stored:
        outcome = await run_case(case)
        bad = [r for r in outcome["results"] if not r["passed"]]
        failures += bool(bad)
        mark = "FAIL" if bad else "ok  "
        print(f"[{mark}] {case['name']}")
        for result in outcome["results"]:
            tick = "ok" if result["passed"] else "XX"
            detail = f"  ({result['detail']})" if result["detail"] and not result["passed"] else ""
            print(f"        {tick} {result['expectation']}{detail}")

    total = len(stored)
    print(f"\n{total - failures}/{total} cases pass")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
