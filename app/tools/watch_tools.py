"""Creating a standing rule, which is not an ordinary action.

Everything else in the registry does one thing once, where the user can see it.
A watcher keeps acting after the conversation has ended, on files the user has
not shown anyone. That difference is why this tool is always gated, whatever the
model thinks: the confirmation is where the user finds out that something will
run on its own, and there is no version of this feature where that is a detail.
"""
from __future__ import annotations

from .. import watch
from .fs_tools import ToolError


def watch_folder(args: dict) -> dict:
    from .. import collab, store

    task_id = store.task_for_session(collab.current_session.get())
    try:
        created = watch.create(
            task_id=task_id,
            name=args.get("name") or "",
            directory=args.get("directory") or ".",
            pattern=args.get("pattern") or "*",
            instruction=args.get("instruction") or "",
        )
    except watch.WatchError as exc:
        raise ToolError(str(exc))
    already = created.pop("already_present", 0)
    return {
        **created,
        "note": (
            f"Watching {created['directory']} for {created['pattern']}. "
            + (f"The {already} file(s) already there were left alone; this acts on "
               "what arrives from now on." if already else
               "It will act on files that arrive from now on.")
        ),
    }


def stop_watching(args: dict) -> dict:
    from .. import store

    target = (args.get("name_or_id") or "").strip().lower()
    for watcher in store.list_watchers():
        if target in (watcher["id"].lower(), watcher["name"].lower()):
            store.delete_watcher(watcher["id"])
            return {"stopped": watcher["name"], "id": watcher["id"]}
    known = ", ".join(w["name"] for w in store.list_watchers()) or "none"
    raise ToolError(f"no watcher called {args.get('name_or_id')!r}. Currently watching: {known}")


def schedule_routine(args: dict) -> dict:
    from .. import collab, routines, store

    task_id = store.task_for_session(collab.current_session.get())
    try:
        created = routines.create(
            task_id=task_id,
            name=args.get("name") or "",
            at=args.get("at") or "",
            days=args.get("days") or "daily",
            instruction=args.get("instruction") or "",
        )
    except routines.RoutineError as exc:
        raise ToolError(str(exc))
    return {
        "id": created["id"],
        "name": created["name"],
        "schedule": created["schedule"],
        "instruction": created["instruction"],
        "note": f"Scheduled {created['schedule']}. Next run: {created['next_run']}.",
    }


def stop_routine(args: dict) -> dict:
    from .. import store

    target = (args.get("name_or_id") or "").strip().lower()
    for routine in store.list_routines():
        if target in (routine["id"].lower(), routine["name"].lower()):
            store.delete_routine(routine["id"])
            return {"stopped": routine["name"], "id": routine["id"]}
    known = ", ".join(r["name"] for r in store.list_routines()) or "none"
    raise ToolError(
        f"no routine called {args.get('name_or_id')!r}. Currently scheduled: {known}")
