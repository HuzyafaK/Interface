"""Watchers: the assistant existing between the times you are typing at it.

A schedule is a guess about when something is ready. A file appearing in a
folder is a fact. For a workspace assistant that makes watchers the more honest
trigger, and it is the one almost nobody offers: *"when a PDF lands in Inbox/,
pull the invoice fields out and append them to invoices.csv."*

Four things decide whether this is trustworthy rather than merely clever, and
none of them is the detection.

**A file is not acted on until it has stopped moving.** A large PDF being copied
in exists on disk long before it is complete, and a watcher that fires on
creation reads half a file and confidently reports nonsense. So a match must be
*stable* -- identical size and mtime across two consecutive polls -- before
anything runs. This is the single most common way naive file watchers produce
garbage.

**Unattended work never auto-approves.** A watcher run hits the same
confirmation gates a conversation does, and there is nobody there to answer
them. Auto-approving would make the gate decorative; dropping the work would
make the watcher unreliable. So the run stops and the question is kept, to be
answered in one pass on return. `harness` already refuses to execute a gated
tool without an answer -- this only changes who is asked and when.

**Everything it does is reversible.** Each run journals under its own session
id, so "undo what the watcher did last night" is one action. This is why undo
was built first.

**It says what happened, including nothing.** A run that produced no result is
recorded as such. A watcher you cannot audit is a watcher you stop trusting, and
silence is indistinguishable from failure.

One more, from the measurements: a 4B model is what will be running these, so a
watcher does one small, stated thing per file. It is not a place for open-ended
autonomy, and the instruction the user writes is passed through as the task
rather than being planned around.
"""
from __future__ import annotations

import asyncio
import fnmatch
import time
import uuid

from . import store
from .config import WORKSPACE
from .tools.fs_tools import ToolError, rel, resolve

# How often the workspace is checked. A stat walk of a real workspace measured
# ~6 ms, so this is cheap; the interval is about not firing on a file that is
# still being written rather than about cost.
POLL_SECONDS = 8.0

# A match must look identical across this many consecutive polls before it is
# considered finished arriving.
STABLE_POLLS = 2

# One watcher, one file at a time, and a ceiling on how much a single sweep may
# start. Dropping forty files into a folder must not launch forty model runs
# competing for one GPU.
MAX_RUNS_PER_SWEEP = 3

# A run that has not finished in this long is not going to. It is marked failed
# so the digest tells the truth rather than showing "running" forever.
RUN_TIMEOUT_SECONDS = 600


class WatchError(Exception):
    """Something about the watcher itself is wrong, and the user must hear it."""


def _validate(directory: str, pattern: str, instruction: str) -> tuple[str, str, str]:
    folder = resolve(directory or ".")
    if folder.exists() and not folder.is_dir():
        raise WatchError(f"{rel(folder)} is a file, not a folder to watch")
    pattern = (pattern or "*").strip() or "*"
    if "/" in pattern or "\\" in pattern:
        raise WatchError(
            "the pattern matches file names, not paths -- use something like *.pdf")
    instruction = (instruction or "").strip()
    if len(instruction) < 10:
        raise WatchError(
            "say what should happen to each file, in a sentence the assistant can act on")
    return rel(folder), pattern, instruction


def create(name: str, directory: str, pattern: str, instruction: str,
           task_id: str | None = None) -> dict:
    """Register a standing rule. Existing files are marked seen, not processed.

    That last part is deliberate and is the difference between a useful feature
    and an alarming one: setting a watcher on a folder of two hundred documents
    must not immediately start two hundred runs. A watcher acts on what arrives
    *after* it exists.
    """
    directory, pattern, instruction = _validate(directory, pattern, instruction)
    watcher = {
        "id": uuid.uuid4().hex[:12],
        "name": (name or "").strip() or f"{pattern} in {directory}",
        "directory": directory,
        "pattern": pattern,
        "instruction": instruction,
        "enabled": 1,
        "created_at": time.time(),
        "task_id": task_id,
    }
    store.save_watcher(watcher)
    for path, (size, mtime) in _matches(watcher).items():
        store.mark_seen(watcher["id"], path, size, mtime)
    return {**watcher, "already_present": len(_matches(watcher))}


def _matches(watcher: dict) -> dict[str, tuple[int, float]]:
    """Files in the watched folder matching its pattern, by stat only."""
    root = WORKSPACE / watcher["directory"] if watcher["directory"] != "." else WORKSPACE
    out: dict[str, tuple[int, float]] = {}
    if not root.is_dir():
        return out
    for entry in root.iterdir():
        if not entry.is_file():
            continue
        if not fnmatch.fnmatch(entry.name, watcher["pattern"]):
            continue
        try:
            st = entry.stat()
        except OSError:
            continue
        out[rel(entry)] = (st.st_size, st.st_mtime)
    return out


# What each file looked like on the previous poll, so "has stopped changing" can
# be answered without keeping a file open or asking the OS for notifications.
_stability: dict[tuple[str, str], tuple[tuple[int, float], int]] = {}


def _stable(watcher_id: str, path: str, stat: tuple[int, float]) -> bool:
    key = (watcher_id, path)
    previous, count = _stability.get(key, (None, 0))
    if previous == stat:
        count += 1
    else:
        count = 1
    _stability[key] = (stat, count)
    return count >= STABLE_POLLS


def pending(watcher: dict) -> list[tuple[str, tuple[int, float]]]:
    """Files this watcher has not accounted for and that have finished arriving."""
    seen = store.seen_files(watcher["id"])
    ready = []
    for path, stat in sorted(_matches(watcher).items()):
        if seen.get(path) == stat:
            continue
        if not _stable(watcher["id"], path, stat):
            continue
        ready.append((path, stat))
    return ready


def prompt_for(watcher: dict, path: str) -> str:
    """What the watcher asks, said plainly and bounded to one file.

    The user's own words are the instruction; everything around them is there to
    stop the model wandering off the one file that triggered this.
    """
    return (
        f"A new file has arrived: {path}\n\n"
        f"Do exactly this with it, and nothing else:\n{watcher['instruction']}\n\n"
        f"Work only on {path} and the files that instruction names. "
        f"If you cannot do it, say plainly what stopped you."
    )


async def run_once(watcher: dict, path: str) -> dict:
    """One file, one run, recorded whatever happens.

    The import is local because `harness` imports `store` and `journal`, and a
    watcher is a caller of the harness rather than a part of it.
    """
    from . import harness

    session_id = f"watch:{watcher['id']}:{uuid.uuid4().hex[:8]}"
    run_id = store.start_run(watcher["id"], path, session_id)
    # A standing rule set up inside a piece of work reports back to it: this
    # is the third hand-off case, the routine leaving its findings and its
    # unanswered questions where the person will look for them.
    if watcher.get("task_id"):
        store.link_session(watcher["task_id"], session_id)

    session = harness.get_session(session_id)
    session.custom_title = f"{watcher['name']} — {path}"

    try:
        result = await asyncio.wait_for(
            harness.run_turn(session, prompt_for(watcher, path)),
            timeout=RUN_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        store.finish_run(run_id, "failed", "it took too long and was stopped")
        return {"run_id": run_id, "status": "failed"}
    except Exception as exc:
        store.finish_run(run_id, "failed", f"{type(exc).__name__}: {exc}")
        return {"run_id": run_id, "status": "failed"}

    # A gate reached with nobody there. The work is held, not abandoned and not
    # waved through, and the question is kept for one pass on return.
    if result.get("pending"):
        gate = result["pending"]
        store.enqueue_approval(
            run_id, session_id, gate["tool_name"], gate,
            gate.get("reason") or f"{gate['tool_name']} needs your say-so")
        session.save()
        store.finish_run(
            run_id, "waiting",
            f"stopped to ask about {gate['tool_name']} — waiting for you")
        # If this run belongs to a piece of work, the question belongs to it too.
        from . import tasks
        tasks.record_open_question(
            session_id, f"{watcher['name']} stopped on {path}: needs your say-so "
                        f"on {gate['tool_name']}")
        return {"run_id": run_id, "status": "waiting"}

    session.save()

    # A watcher whose output lands where it is watching would otherwise trigger
    # itself: summarise every .txt into a .txt in the same folder, and the
    # summary is a new file, which is summarised, forever. Nothing in the
    # instruction makes this visible to the user, and unattended it would fill a
    # disk overnight.
    #
    # The journal already knows exactly which files this run touched, so they
    # are accounted for here. A watcher never reacts to its own work.
    _absorb_own_output(watcher, result["events"])

    answer = next(
        (e.get("content") for e in reversed(result["events"])
         if e.get("type") in ("answer", "clarify")), "")
    changed = [e for e in result["events"] if e.get("type") == "changes"]
    summary = "; ".join(c["summary"] for c in changed) if changed else (answer or "")
    # A run that changed nothing is a real outcome and is said as one. Silence
    # is indistinguishable from failure, and a watcher you cannot audit is one
    # you stop trusting.
    store.finish_run(run_id, "done" if changed else "nothing",
                     summary or "it ran and produced no result")
    return {"run_id": run_id, "status": "done" if changed else "nothing",
            "summary": summary}


def _absorb_own_output(watcher: dict, events: list[dict]) -> None:
    """Mark everything this run changed as already seen by this watcher."""
    for event in events:
        if event.get("type") != "changes":
            continue
        for path in event.get("paths", ()):
            full = WORKSPACE / path
            try:
                st = full.stat()
            except OSError:
                continue
            store.mark_seen(watcher["id"], path, st.st_size, st.st_mtime)


async def sweep() -> list[dict]:
    """One pass over every enabled watcher. Returns what it started."""
    from . import settings

    if not settings.background_allowed():
        return []
    started: list[dict] = []
    for watcher in store.list_watchers(only_enabled=True):
        for path, stat in pending(watcher)[:MAX_RUNS_PER_SWEEP]:
            # Marked seen *before* running. A run that crashes must not be
            # retried forever on the same file; it is recorded as failed once,
            # which is visible, rather than looping quietly.
            store.mark_seen(watcher["id"], path, *stat)
            store.watcher_fired(watcher["id"])
            outcome = await run_once(watcher, path)
            started.append({"watcher": watcher["name"], "path": path, **outcome})
    return started


_task: asyncio.Task | None = None


async def _loop() -> None:
    while True:
        try:
            await sweep()
        except Exception:
            # A watcher failing must never take the app down with it.
            pass
        await asyncio.sleep(POLL_SECONDS)


def start() -> None:
    global _task
    if _task is None or _task.done():
        _task = asyncio.create_task(_loop())


def stop() -> None:
    if _task is not None and not _task.done():
        _task.cancel()


def digest() -> dict:
    """What happened while you were not looking.

    Deliberately not a notification per run: forty files arriving is one thing
    that happened, not forty. It is counted, and the detail is there if wanted.
    """
    runs = store.list_runs(limit=50, unseen_only=True)
    approvals = store.open_approvals()
    counts: dict[str, int] = {}
    for run in runs:
        counts[run["status"]] = counts.get(run["status"], 0) + 1
    return {
        "runs": runs,
        "counts": counts,
        "waiting": len(approvals),
        "total": len(runs),
    }


def preamble() -> str:
    """What is already being watched, injected into every system prompt.

    Without this the model has no way to answer "what are you watching?" except
    by guessing, and no way to know that the rule it is about to create already
    exists. Standing rules are cheap to state and expensive to duplicate.
    """
    watchers = store.list_watchers()
    if not watchers:
        return ""
    lines = []
    for w in watchers:
        state = "" if w["enabled"] else " (paused)"
        lines.append(
            f"- {w['name']}{state}: when a file matching {w['pattern']} arrives in "
            f"{w['directory']}, {w['instruction']}")
    return (
        "\nStanding rules already set up. Do not create one that duplicates these; "
        "if the user asks for something already covered, say it is already "
        "running:\n"
        + "\n".join(lines)
        + "\n"
    )
