"""The few things about a task the harness cannot work out for itself.

Everything factual -- which files changed, what was approved, what is waiting --
is derived from the journal, the gates and the approval queue, because those are
records of what happened rather than accounts of it. What is left is what only
the conversation knows: why the work is being done, what the user has settled on
in words, and which existing piece of work this window should join.

These tools are deliberately small and deliberately few. A model given a rich
API for editing its own state record will use it, badly, and a task that is
sometimes wrong is worse than no task at all -- its entire value is being
trustworthy once the conversation that produced it is gone.
"""
from __future__ import annotations

from .. import store, tasks
from .fs_tools import ToolError


def _current(session_id: str) -> str:
    task_id = store.task_for_session(session_id)
    if not task_id:
        raise ToolError(
            "there is no piece of work open in this conversation yet — one starts "
            "by itself as soon as something on disk changes")
    return task_id


def set_goal(args: dict) -> dict:
    """What this work is for, in the user's words."""
    from .. import collab

    session_id = collab.current_session.get()
    goal = (args.get("goal") or "").strip()
    if len(goal) < 8:
        raise ToolError("say what the work is for, in a sentence")

    task_id = store.task_for_session(session_id)
    if not task_id:
        task = tasks.create(args.get("title") or goal[:60], goal, session_id)
        return {"task": task["title"], "goal": goal, "note": "started tracking this work"}

    task = store.get_task(task_id)
    task["goal"] = goal
    if args.get("title"):
        task["title"] = args["title"]
    task["updated_at"] = __import__("time").time()
    store.save_task(task)
    return {"task": task["title"], "goal": goal, "note": "goal recorded"}


def note_decision(args: dict) -> dict:
    """Something the user has settled that no gate recorded."""
    from .. import collab

    session_id = collab.current_session.get()
    text = (args.get("decision") or "").strip()
    if len(text) < 5:
        raise ToolError("say what was decided")
    store.add_task_note(_current(session_id), "decision", text, session_id)
    return {"recorded": text}


def note_open_question(args: dict) -> dict:
    """Something left unresolved, so the next window inherits it."""
    from .. import collab

    session_id = collab.current_session.get()
    text = (args.get("question") or "").strip()
    if len(text) < 5:
        raise ToolError("say what is still open")
    store.add_task_note(_current(session_id), "open", text, session_id)
    return {"recorded": text}


def resume_work(args: dict) -> dict:
    """Attach this conversation to a piece of work started elsewhere."""
    from .. import collab

    session_id = collab.current_session.get()
    found = tasks.find(args.get("name_or_id") or "")
    if found is None:
        known = ", ".join(t["title"] for t in store.list_tasks("open", limit=10)) or "none"
        raise ToolError(
            f"no open work called {args.get('name_or_id')!r}. Currently open: {known}")
    tasks.attach(found["id"], session_id)
    state = tasks.state(found["id"])
    return {
        "task": found["title"],
        "goal": found["goal"],
        "files": [f["path"] for f in state["files"]],
        "decisions": state["decisions"],
        "open": [o["text"] for o in state["open"]],
        "note": "this conversation is now part of that work; its state is in your "
                "instructions from here on",
    }


def finish_work(args: dict) -> dict:
    from .. import collab

    session_id = collab.current_session.get()
    task_id = _current(session_id)
    task = store.get_task(task_id)
    task["status"] = "done"
    task["updated_at"] = __import__("time").time()
    store.save_task(task)
    return {"closed": task["title"]}
