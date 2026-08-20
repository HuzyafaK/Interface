"""Work that happens on a clock rather than because you asked.

*"Every weekday at 8, summarise what changed in the project folder and leave it
in Daily/."*

The scheduling is the easy part and is about twenty lines below. What actually
decides whether this is worth having:

**A missed run is run late and said to be late.** A laptop is asleep at 08:00
far more often than it is awake. Silently skipping is the behaviour that makes
people stop relying on a routine — you come back at ten and cannot tell whether
it ran and found nothing or never ran at all. So a routine whose time has passed
today runs when the machine is next available, and the record says it was late.
The alternative, firing every missed day at once after a week away, is worse
than useless, so lateness is per-day: one run per scheduled day, at most.

**"Has today's run happened" is asked of a date, not a timestamp.** Arithmetic
on timestamps goes wrong when a machine sleeps, wakes, or crosses a clock
change; comparing `2026-08-20` to `2026-08-20` does not.

**It waits for the machine rather than competing for it.** A routine holds the
GPU for as long as it runs, and a local model is the only model — a routine that
starts while you are mid-sentence makes your own answer slow, and you will blame
the app rather than the routine you forgot you set. So it defers while a
conversation is in flight, and says so if it had to wait.

**Everything else is the watcher machinery.** Gates become held questions in the
approval queue, changes are journalled and reversible, results are reported in
the same digest. A routine is a different trigger, not a different kind of work,
and building it as a second system would have meant a second set of these
guarantees to get right.
"""
from __future__ import annotations

import asyncio
import re
import time
import uuid
from datetime import datetime

from . import store

# Checked this often. The resolution that matters is "did the minute pass",
# and a routine that starts within a minute of its time is on time by any
# standard a person applies to their own morning.
TICK_SECONDS = 30.0

RUN_TIMEOUT_SECONDS = 900

DAY_NAMES = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
WEEKDAYS = DAY_NAMES[:5]
WEEKEND = DAY_NAMES[5:]

_TIME = re.compile(r"^\s*(\d{1,2})\s*[:.]?\s*(\d{2})?\s*(am|pm)?\s*$", re.I)


class RoutineError(Exception):
    """Something about the schedule itself is wrong, and the user must hear it."""


def parse_time(text: str) -> str:
    """Any reasonable spelling of a time to `HH:MM`, or a refusal.

    Deliberately strict about what it accepts and deliberately generous about
    the shapes: the model writes this argument, and a schedule that silently
    means something other than what the user said is worse than one that fails
    loudly at the moment it is set up.
    """
    match = _TIME.match(str(text or ""))
    if not match:
        raise RoutineError(
            f"{text!r} is not a time this understands — write it like 08:00 or 6pm")
    hour = int(match.group(1))
    minute = int(match.group(2) or 0)
    suffix = (match.group(3) or "").lower()
    if suffix == "pm" and hour < 12:
        hour += 12
    elif suffix == "am" and hour == 12:
        hour = 0
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise RoutineError(f"{text!r} is not a real time of day")
    return f"{hour:02d}:{minute:02d}"


def parse_days(text: str) -> str:
    """"weekdays", "daily", "mon,wed,fri" -> a canonical comma-joined list."""
    raw = str(text or "").strip().lower()
    if not raw or raw in {"daily", "every day", "everyday", "all", "each day"}:
        return ",".join(DAY_NAMES)
    if raw in {"weekdays", "weekday", "working days", "week days"}:
        return ",".join(WEEKDAYS)
    if raw in {"weekends", "weekend"}:
        return ",".join(WEEKEND)

    chosen = []
    for part in re.split(r"[,\s/]+", raw):
        if not part:
            continue
        stem = part[:3]
        if stem in DAY_NAMES:
            if stem not in chosen:
                chosen.append(stem)
        else:
            raise RoutineError(
                f"{part!r} is not a day — use names like mon or tue, or say "
                "'weekdays' or 'daily'")
    if not chosen:
        raise RoutineError("say which days this should run on")
    return ",".join(d for d in DAY_NAMES if d in chosen)


def describe(routine: dict) -> str:
    """The schedule as a person would say it."""
    days = routine["days"].split(",")
    if days == list(DAY_NAMES):
        when = "every day"
    elif days == list(WEEKDAYS):
        when = "every weekday"
    elif days == list(WEEKEND):
        when = "at weekends"
    else:
        when = "on " + ", ".join(d.capitalize() for d in days)
    return f"{when} at {routine['at']}"


def create(name: str, at: str, days: str, instruction: str,
           task_id: str | None = None) -> dict:
    instruction = (instruction or "").strip()
    if len(instruction) < 10:
        raise RoutineError(
            "say what the routine should do, in a sentence the assistant can act on")
    routine = {
        "id": uuid.uuid4().hex[:12],
        "name": (name or "").strip() or "Routine",
        "at": parse_time(at),
        "days": parse_days(days),
        "instruction": instruction,
        "enabled": 1,
        "created_at": time.time(),
        "task_id": task_id,
    }
    store.save_routine(routine)
    # Today is marked as already done if its time has already passed. Setting up
    # a routine for 8am at 9am must not fire it immediately -- the user asked for
    # tomorrow, not for now.
    now = datetime.now()
    if _today(now) in routine["days"].split(",") and now.strftime("%H:%M") >= routine["at"]:
        store.routine_ran(routine["id"], now.strftime("%Y-%m-%d"))
        # It has not actually run; the counter is corrected so the record is honest.
        store.save_routine(routine)
    return {**routine, "schedule": describe(routine),
            "next_run": next_run_description(routine, now)}


def _today(now: datetime) -> str:
    return DAY_NAMES[now.weekday()]


def is_due(routine: dict, now: datetime | None = None) -> tuple[bool, bool]:
    """(due, late). Late means its time passed while nobody was listening."""
    now = now or datetime.now()
    if not routine["enabled"]:
        return False, False
    if _today(now) not in routine["days"].split(","):
        return False, False
    today = now.strftime("%Y-%m-%d")
    if routine.get("last_run_date") == today:
        return False, False
    current = now.strftime("%H:%M")
    if current < routine["at"]:
        return False, False
    # More than a few minutes past means the machine was not around for it.
    scheduled = datetime.strptime(f"{today} {routine['at']}", "%Y-%m-%d %H:%M")
    return True, (now - scheduled).total_seconds() > 300


def next_run_description(routine: dict, now: datetime | None = None) -> str:
    now = now or datetime.now()
    days = routine["days"].split(",")
    today = _today(now)
    if today in days and now.strftime("%H:%M") < routine["at"] \
            and routine.get("last_run_date") != now.strftime("%Y-%m-%d"):
        return f"today at {routine['at']}"
    order = list(DAY_NAMES)
    start = order.index(today)
    for step in range(1, 8):
        day = order[(start + step) % 7]
        if day in days:
            label = "tomorrow" if step == 1 else day.capitalize()
            return f"{label} at {routine['at']}"
    return describe(routine)


def prompt_for(routine: dict, late: bool) -> str:
    """What the routine asks. The user's own words, bounded and dated."""
    now = datetime.now()
    opening = (
        f"This is a scheduled routine: {routine['name']}, {describe(routine)}. "
        f"It is now {now.strftime('%A %d %B, %H:%M')}."
    )
    if late:
        opening += (
            f" It was due at {routine['at']} and is running late, because this "
            "machine was not available then."
        )
    return (
        f"{opening}\n\nDo exactly this, and nothing else:\n{routine['instruction']}\n\n"
        "Nobody is watching, so do not ask questions — if something is genuinely "
        "unclear, do the most obvious reading of it and say what you assumed. "
        "If you cannot do it, say plainly what stopped you."
    )


async def run_once(routine: dict, late: bool = False) -> dict:
    """One scheduled run, recorded whatever happens.

    Shares the watcher's run record and digest on purpose: the user wants one
    list of what happened while they were away, not two.
    """
    from . import harness, watch

    session_id = f"watch:{routine['id']}:{uuid.uuid4().hex[:8]}"
    label = f"{routine['name']} — {describe(routine)}"
    run_id = store.start_run(routine["id"], label, session_id,
                             kind="routine", late=late)
    store.routine_ran(routine["id"], datetime.now().strftime("%Y-%m-%d"))

    # A standing rule set up inside a piece of work reports back to it: this
    # is the third hand-off case, the routine leaving its findings and its
    # unanswered questions where the person will look for them.
    if routine.get("task_id"):
        store.link_session(routine["task_id"], session_id)

    session = harness.get_session(session_id)
    session.custom_title = label
    try:
        result = await asyncio.wait_for(
            harness.run_turn(session, prompt_for(routine, late)),
            timeout=RUN_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        store.finish_run(run_id, "failed", "it took too long and was stopped")
        return {"run_id": run_id, "status": "failed"}
    except Exception as exc:
        store.finish_run(run_id, "failed", f"{type(exc).__name__}: {exc}")
        return {"run_id": run_id, "status": "failed"}

    if result.get("pending"):
        gate = result["pending"]
        store.enqueue_approval(run_id, session_id, gate["tool_name"], gate,
                               gate.get("reason") or f"{gate['tool_name']} needs your say-so")
        session.save()
        store.finish_run(run_id, "waiting",
                         f"stopped to ask about {gate['tool_name']} — waiting for you")
        from . import tasks
        tasks.record_open_question(
            session_id, f"{routine['name']} stopped and needs your say-so on "
                        f"{gate['tool_name']}")
        return {"run_id": run_id, "status": "waiting"}

    session.save()
    answer = next((e.get("content") for e in reversed(result["events"])
                   if e.get("type") in ("answer", "clarify")), "")
    changed = [e for e in result["events"] if e.get("type") == "changes"]
    summary = "; ".join(c["summary"] for c in changed) if changed else (answer or "")
    store.finish_run(run_id, "done" if changed else "nothing",
                     summary or "it ran and produced no result")
    return {"run_id": run_id, "status": "done" if changed else "nothing",
            "summary": summary}


async def tick() -> list[dict]:
    """One pass over the clock. Returns what it started."""
    from . import harness

    from . import settings

    if not settings.background_allowed():
        return []
    started = []
    for routine in store.list_routines(only_enabled=True):
        due, late = is_due(routine)
        if not due:
            continue
        # The machine belongs to whoever is typing at it. A routine that starts
        # mid-conversation makes the user's own answer slow, and they will blame
        # the app rather than the routine they set up last week.
        if harness.busy():
            continue
        outcome = await run_once(routine, late)
        started.append({"routine": routine["name"], "late": late, **outcome})
    return started


_task: asyncio.Task | None = None


async def _loop() -> None:
    while True:
        try:
            await tick()
        except Exception:
            pass  # a routine failing must never take the app down with it
        await asyncio.sleep(TICK_SECONDS)


def start() -> None:
    global _task
    if _task is None or _task.done():
        _task = asyncio.create_task(_loop())


def stop() -> None:
    if _task is not None and not _task.done():
        _task.cancel()


def preamble() -> str:
    """What is already scheduled, so the model does not offer to set it up again."""
    routines = store.list_routines()
    if not routines:
        return ""
    lines = [
        f"- {r['name']}{'' if r['enabled'] else ' (paused)'}: {describe(r)}, "
        f"{r['instruction']}"
        for r in routines
    ]
    return (
        "\nScheduled routines already set up. Do not create one that duplicates "
        "these; if the user asks for something already covered, say it is already "
        "running:\n" + "\n".join(lines) + "\n"
    )
