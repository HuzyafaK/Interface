"""HTTP surface over the runtime and the harness, plus the static frontend.

Note what is absent: there is no endpoint to set a model, a context size, or a
thinking mode for a turn. Those are decisions the runtime makes from
measurements. The API exposes what was decided and why; it does not take
instructions about it. The single exception is pinning a model for a
conversation, which exists for deliberate experiments, not for daily use.
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import cases as cases_mod
from . import (collab, files, grants, harness, journal, memory, ollama_client,
               probe,
               routines, settings, setup, store, tasks, watch)
from .tools import fs_tools
from .tools.fs_tools import ToolError
from .config import STATE_DIR, WORKSPACE
from .runtime import capability, catalogue, endpoint, hardware, residency, wsl
from .runtime import profile as profile_mod
from .tools import sandbox_verify
from .tools.registry import TOOLS

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

# Turns that are currently streaming and could be left to finish alone.
_DETACHABLE: dict[str, asyncio.Event] = {}


def _job_id(session) -> int:
    rows = [r for r in store.list_runs(limit=20)
            if r["kind"] == "job" and r["session_id"] == session.id]
    return rows[0]["id"] if rows else 0


def _record_detached(session, result: dict, started: float) -> None:
    """Where a detached turn's outcome goes once nobody is watching."""
    run_id = _job_id(session)
    if not run_id:
        return
    session.save()
    if result.get("pending"):
        gate = result["pending"]
        store.enqueue_approval(run_id, session.id, gate["tool_name"], gate,
                               gate.get("reason") or "")
        store.finish_run(run_id, "waiting",
                         f"stopped to ask about {gate['tool_name']}")
        return
    changed = [e for e in result["events"] if e.get("type") == "changes"]
    answer = next((e.get("content") for e in reversed(result["events"])
                   if e.get("type") in ("answer", "clarify")), "")
    summary = "; ".join(c["summary"] for c in changed) or (answer or "")[:300]
    store.finish_run(run_id, "done" if changed else "nothing",
                     summary or "it finished and produced no result")

app = FastAPI(title="Local Assistant")

# Calibration state, so the UI can show honest progress on first run.
_calibration: dict = {"status": "idle", "model": None, "context": None, "log": []}
_residency: dict = {"primary": None, "resident": [], "note": "", "warmed": []}
# Probe readouts per model, so feature gating survives a page reload.
_probe_results: dict[str, list] = {}


class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str
    # Workspace-relative paths of images attached to this turn.
    images: list[str] = []


class ConfirmRequest(BaseModel):
    session_id: str
    action_id: str
    approved: bool
    remember: bool = False


class PinRequest(BaseModel):
    session_id: str
    model: str | None = None  # None clears the pin and returns to routing


# ------------------------------------------------------------------ lifecycle

async def calibrate_all(force: bool = False) -> dict:
    """Measure every installed model against this machine.

    Runs on startup. The user is never asked to do this, and never asked to
    repeat it: profiles carry the machine and model fingerprints that produced
    them, so a GPU change, a model update or an app update invalidates them
    automatically.
    """
    # A forced calibration is exactly when the cached view should be discarded.
    installed = await ollama_client.installed_models(refresh=force)
    if force:
        hardware.detect(refresh=True)
    usable = [m for m in installed if m["supports_tools"]]
    if not usable:
        # Ollama was not answering, or has no tool-capable model. Either way the
        # app is not "ready" -- it is waiting, and it says so. A blank readout
        # labelled ready is how a startup-order race becomes a dead app.
        _calibration.update(status="waiting", model=None, context=None,
                            detail=endpoint.diagnosis() if not installed
                            else "no installed model supports tools")
        return _calibration
    _calibration.update(status="running", log=[], detail=None)

    for entry in usable:
        _calibration["model"] = entry["name"]
        try:
            profile = await profile_mod.get(
                entry["name"], force=force,
                on_step=lambda c: _calibration.update(context=c),
            )
            _calibration["log"].append(
                {"model": entry["name"], "max_context": profile.max_context,
                 "tokens_per_second": profile.peak_tokens_per_second}
            )
        except Exception as exc:
            _calibration["log"].append({"model": entry["name"], "error": str(exc)[:200]})

    # Now that every model is measured, work out which of them can ever actually
    # be chosen on this machine, and retire the rest from routing. A model that
    # is never selected is not a fallback, it is a slower first run and a claim
    # the product does not honour.
    machine = hardware.detect()
    keep, idle = residency.useful_models(profile_mod._MEMO, machine.vram_mb)
    for model_id, why in idle.items():
        profile_mod._MEMO.pop(model_id, None)
        _calibration["log"].append({"model": model_id, "retired": why})
    _residency["retired"] = idle

    # Calibration ends with whichever model was measured last, at whichever
    # context was measured last. Leaving it that way means the first real prompt
    # reloads. So the run finishes by putting the right model in the GPU.
    await warm_primary()

    _calibration.update(status="ready", model=None, context=None)
    return _calibration


async def warm_primary() -> dict | None:
    """Put the model the router will most likely want into the GPU, and hold it."""
    machine = hardware.detect()
    plan = residency.co_resident_plan(profile_mod._MEMO, machine.vram_mb)
    if not plan:
        return None

    warmed = []
    for model_id in plan:
        profile = profile_mod._MEMO[model_id]
        try:
            warmed.append(await ollama_client.warm(model_id, profile.max_context))
        except Exception as exc:
            warmed.append({"model": model_id, "error": str(exc)[:120]})
    _residency.update(
        primary=plan[0],
        resident=plan,
        # Naming the constraint is the point: on a small card this is why the
        # other model is not instant, and on a big one why both are.
        note=("both models stay loaded — no switching cost"
              if len(plan) > 1 else
              f"{machine.vram_mb / 1024:.0f} GB of VRAM holds one model at a time, "
              f"so {catalogue.label_for(plan[0])} stays resident"),
        warmed=warmed,
    )
    return _residency


async def _calibrate_until_ready() -> None:
    """Keep trying until there is something to calibrate.

    Starting this app before Ollama finishes booting is the normal case, not an
    edge case, and on WSL the connection comes and goes on its own. Waiting is
    the correct behaviour; giving up once and reporting an empty system is not.
    """
    delay = 3
    while True:
        result = await calibrate_all()
        if result["status"] == "ready":
            return
        await asyncio.sleep(delay)
        delay = min(delay * 2, 30)


@app.on_event("startup")
async def _startup() -> None:
    # Before anything else: stop WSL shutting Ollama down underneath us. Without
    # this, a preloaded model is unloaded seconds later along with the VM, and
    # every symptom looks like Ollama being flaky rather than absent.
    await asyncio.to_thread(wsl.start)
    # Prove the sandbox on this machine before trusting it. Until every escape
    # attempt is confirmed blocked, run_code keeps asking for confirmation.
    await asyncio.to_thread(sandbox_verify.verify)
    # Bring the change store level with the disk once, so the first write of the
    # session diffs against reality rather than against whatever was true when
    # the app last closed -- and drop what has aged out of being undoable.
    await asyncio.to_thread(journal.sync)
    await asyncio.to_thread(journal.prune)
    # Standing rules resume with the app. They are stored, not held in memory,
    # precisely so that closing the window does not quietly cancel them.
    watch.start()
    routines.start()
    # Everything this machine needs, fetched without being asked for -- but
    # visibly. Runs before calibration because calibration needs a model to
    # measure, and on a fresh machine there is not one yet.
    async def _prepare() -> None:
        await setup.provision()
        await _calibrate_until_ready()

    # Non-blocking: the UI is usable immediately and shows the progress.
    asyncio.create_task(_prepare())


@app.on_event("shutdown")
async def _shutdown() -> None:
    watch.stop()
    routines.stop()
    # The held session is ours; it goes when we go.
    await asyncio.to_thread(wsl.stop)


# -------------------------------------------------------------------- reading

@app.get("/api/system")
async def system():
    """Everything the UI needs to describe this machine honestly."""
    machine = hardware.detect()
    profiles = {
        mid: {
            "label": p.model_id,
            "max_context": p.max_context,
            "default_context": p.default_context,
            "tokens_per_second": p.peak_tokens_per_second,
            "trained_context": p.architecture.get("trained_context"),
            "quantisation": p.architecture.get("quantisation"),
            "parameter_size": p.architecture.get("parameter_size"),
            "tested": p.tested,
            "notes": p.notes,
            "headline": p.headline(),
            # What this model can carry, and where the harness carries it. A 4B
            # model is not a small large model; the product should say so.
            "features": capability.assess(p, _probe_results.get(mid)),
            "features_summary": capability.summary(
                capability.assess(p, _probe_results.get(mid))),
            "rungs": [
                {"context": r.context, "fits_on_gpu": r.fits_on_gpu,
                 "vram_mb": r.vram_mb, "tokens_per_second": r.tokens_per_second}
                for r in p.rungs
            ],
        }
        for mid, p in profile_mod._MEMO.items()
    }
    return {
        "machine": machine.to_dict(),
        "machine_description": hardware.describe(machine),
        "workspace": str(WORKSPACE),
        "profiles": profiles,
        "calibration": _calibration,
        "residency": _residency,
        "host": wsl.status(),
        "sandbox": {**sandbox_verify.report(), "summary": sandbox_verify.summary()},
        "models": await ollama_client.installed_models(),
    }


@app.post("/api/recalibrate")
async def recalibrate():
    return await calibrate_all(force=True)


@app.get("/api/tools")
async def tools():
    return [
        {"name": t.name, "description": t.description, "risk": t.risk,
         "confirmation": "always" if t.confirm is True
         else ("conditional" if callable(t.confirm) else "never")}
        for t in TOOLS.values()
    ]


@app.get("/api/memory")
async def get_memory():
    return memory.all_facts()


@app.delete("/api/memory/{subject}")
async def drop_memory(subject: str):
    return {"forgotten": memory.forget(subject)}


@app.get("/api/sessions")
async def sessions():
    return store.list_sessions()


class RenameRequest(BaseModel):
    title: str


@app.post("/api/session/{session_id}/rename")
async def rename_session(session_id: str, req: RenameRequest):
    if not store.rename_session(session_id, req.title):
        raise HTTPException(404, "no such conversation")
    if session_id in harness.SESSIONS:
        harness.SESSIONS[session_id].custom_title = req.title.strip()[:120]
    return {"id": session_id, "title": req.title.strip()[:120]}


class PinToggleRequest(BaseModel):
    pinned: bool


@app.post("/api/session/{session_id}/pin")
async def pin_session(session_id: str, req: PinToggleRequest):
    if not store.set_pinned(session_id, req.pinned):
        raise HTTPException(404, "no such conversation")
    return {"id": session_id, "pinned": req.pinned}


@app.get("/api/session/{session_id}")
async def get_session(session_id: str):
    session = harness.get_session(session_id)
    return {
        "session_id": session.id,
        "transcript": session.transcript,
        "pending": session.pending_dict(),
        "capabilities": session.capabilities,
        "decision": session.last_decision,
        "pinned_model": session.pinned_model,
        "usage": harness.usage(session),
    }


@app.delete("/api/session/{session_id}")
async def drop_session(session_id: str):
    harness.SESSIONS.pop(session_id, None)
    store.delete_session(session_id)
    return {"deleted": session_id}


@app.get("/api/traces")
async def traces(session_id: str | None = None, limit: int = 200):
    return store.read_traces(session_id, limit)


@app.post("/api/friction-log")
async def friction_log():
    path = STATE_DIR / "friction.jsonl"
    return {"path": str(path), "entries": store.export_friction(path)}


@app.get("/api/instances")
async def instances():
    """Who else is working in this workspace right now."""
    collab.heartbeat()
    return {
        "me": {"id": collab.INSTANCE_ID, "kind": collab.INSTANCE_KIND},
        "peers": collab.peers(),
        "recent_activity": collab.recent_activity(),
    }


@app.get("/api/cases")
async def list_cases():
    return {"cases": cases_mod.load_cases(),
            "promotable": cases_mod.promotable_failures(limit=12),
            "expectations": cases_mod.EXPECTATIONS}


class PromoteRequest(BaseModel):
    name: str
    messages: list[str]
    expect: dict


@app.post("/api/cases")
async def promote_case(req: PromoteRequest):
    """Turn a real failure into a permanent case. The loop that compounds."""
    try:
        path = cases_mod.save_case(req.name, req.messages, req.expect, origin="promoted")
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"saved": str(path), "count": len(cases_mod.load_cases())}


@app.delete("/api/cases/{name}")
async def remove_case(name: str):
    return {"deleted": cases_mod.delete_case(name)}


# ---------------------------------------------------------------------- files

@app.get("/api/file")
async def read_file(path: str):
    """Serve a workspace file so the preview panel can show it.

    Served with a restrictive CSP and `sandbox`-friendly headers: a generated
    page is content to look at, not code that should be able to reach anything.
    """
    try:
        target = fs_tools.resolve(path)
    except ToolError as exc:
        raise HTTPException(400, str(exc))
    if not target.exists() or not target.is_file():
        raise HTTPException(404, "no such file")
    return FileResponse(
        target,
        headers={
            "Cache-Control": "no-store",
            "Content-Security-Policy":
                "default-src 'none'; img-src 'self' data:; style-src 'unsafe-inline'; "
                "script-src 'unsafe-inline'; font-src data:;",
        },
    )


@app.get("/api/file/info")
async def file_info(path: str):
    try:
        return files.describe(path)
    except ToolError as exc:
        raise HTTPException(404, str(exc))


class OpenRequest(BaseModel):
    path: str


@app.post("/api/file/open")
async def open_file(req: OpenRequest):
    """Open a created file in whatever the system uses for it."""
    try:
        return files.open_with_os(req.path)
    except ToolError as exc:
        raise HTTPException(400, str(exc))


class SaveRequest(BaseModel):
    path: str
    content: str


@app.post("/api/file/save")
async def save_file(req: SaveRequest):
    """Write an edit made in the editing panel.

    This is the user typing, not the model proposing, so there is no
    confirmation gate — but it is still the workspace, so it still goes through
    `resolve`, and it still records the version so the lost-update guard between
    windows keeps working.
    """
    try:
        target = fs_tools.resolve(req.path)
    except ToolError as exc:
        raise HTTPException(400, str(exc))
    target.parent.mkdir(parents=True, exist_ok=True)
    # Exactly the characters the editor holds -- see fs_tools.write_file.
    target.write_text(req.content, encoding="utf-8", newline="")
    collab.record_write(fs_tools.rel(target))
    collab.observed(fs_tools.rel(target), target.stat().st_mtime)
    return files.describe(fs_tools.rel(target))


class DetachRequest(BaseModel):
    session_id: str


class AttachRequest(BaseModel):
    session_id: str


class ApprovalDecision(BaseModel):
    approved: bool
    remember: bool = False


class UndoRequest(BaseModel):
    session_id: str | None = None
    entry_id: int | None = None


class RewindRequest(BaseModel):
    session_id: str
    # Drop this user message and everything after it, so an edited question is
    # answered from the same starting point rather than on top of the old answer.
    index: int


@app.post("/api/rewind")
async def rewind(req: RewindRequest):
    """Cut the conversation back to just before a given user message."""
    session = harness.get_session(req.session_id)
    user_turns = [i for i, item in enumerate(session.transcript)
                  if item.get("role") == "user"]
    if req.index < 0 or req.index >= len(user_turns):
        raise HTTPException(400, "no such message")

    cut = user_turns[req.index]
    session.transcript = session.transcript[:cut]

    # The model's own history is cut to match, counting user messages so the two
    # stay in step even though the model sees tool results the transcript does not.
    kept, seen = [], 0
    for message in session.messages:
        is_user_turn = (message["role"] == "user"
                        and not message["content"].startswith(("[tool_result:", "[harness]")))
        if is_user_turn:
            if seen == req.index:
                break
            seen += 1
        kept.append(message)
    session.messages = kept
    session.pending = None
    session.save()
    return {"session_id": session.id, "transcript": session.transcript}


@app.get("/api/changes")
async def changes(session_id: str | None = None, limit: int = 30):
    """What the assistant has done to your files, most recent first.

    This is the answer to the question that decides whether an assistant with
    file access is usable at all: *what did it just change, and can I take it
    back?* It is a list, not a diff -- the point is recognition, not review.
    """
    entries = store.list_changes(session_id, limit=limit)
    return {
        "changes": [
            {
                "id": e["id"],
                "turn": e["turn"],
                "tool": e["tool"],
                "summary": e["summary"],
                "ts": e["ts"],
                "paths": [c["path"] for c in e["changes"]],
                "reversible": all(c.get("recoverable", True) for c in e["changes"]),
            }
            for e in entries
        ],
        "undoable": store.last_undoable(session_id) if session_id else None,
    }


@app.get("/api/setup")
async def setup_state():
    """What first-run provisioning is doing, so a long download is legible."""
    return setup.state()


@app.get("/api/settings")
async def read_settings():
    """The settings, with what each one is for, so the UI needs no copy of its own."""
    return {
        "values": settings.all_settings(),
        "spec": [
            {"key": s.key, "label": s.label, "help": s.help, "kind": s.kind,
             "choices": list(s.choices), "section": s.section}
            for s in settings.SETTINGS.values()
        ],
    }


@app.post("/api/settings")
async def write_settings(values: dict):
    return {"values": settings.update(values)}


@app.get("/api/grants")
async def list_grants():
    """Folders the user has opened for reading, and when."""
    return {"grants": grants.granted()}


@app.delete("/api/grants")
async def revoke_grant(path: str):
    if not grants.revoke(path):
        raise HTTPException(404, "that folder was not open")
    return {"closed": path}


@app.get("/api/tasks")
async def list_tasks(status: str = "open"):
    """Work in progress, most recently touched first."""
    out = []
    for task in store.list_tasks(None if status == "all" else status):
        full = tasks.state(task["id"])
        out.append({**full, "summary": tasks.summary_line(full)})
    return {"tasks": out}


@app.get("/api/tasks/{task_id}")
async def read_task(task_id: str):
    full = tasks.state(task_id)
    if full is None:
        raise HTTPException(404, "no such task")
    return {**full, "summary": tasks.summary_line(full)}


@app.post("/api/tasks/{task_id}/attach")
async def attach_task(task_id: str, req: AttachRequest):
    """Point this window at work started in another one."""
    if not tasks.attach(task_id, req.session_id):
        raise HTTPException(404, "no such task")
    session = harness.get_session(req.session_id)
    session.ensure_system()
    session.save()
    return {**tasks.state(task_id)}


@app.post("/api/tasks/{task_id}/close")
async def close_task(task_id: str):
    task = store.get_task(task_id)
    if task is None:
        raise HTTPException(404, "no such task")
    task["status"] = "done" if task["status"] == "open" else "open"
    task["updated_at"] = __import__("time").time()
    store.save_task(task)
    return {"id": task_id, "status": task["status"]}


@app.post("/api/tasks/notes/{note_id}/settle")
async def settle_note(note_id: int):
    if not store.settle_task_note(note_id):
        raise HTTPException(404, "no such open item")
    return {"settled": note_id}


@app.get("/api/routines")
async def list_routines():
    """Everything scheduled, and when each will next run."""
    from datetime import datetime

    now = datetime.now()
    return {"routines": [
        {**r,
         "schedule": routines.describe(r),
         "next_run": routines.next_run_description(r, now)}
        for r in store.list_routines()
    ]}


@app.delete("/api/routines/{routine_id}")
async def remove_routine(routine_id: str):
    if not store.get_routine(routine_id):
        raise HTTPException(404, "no such routine")
    store.delete_routine(routine_id)
    return {"removed": routine_id}


@app.post("/api/routines/{routine_id}/pause")
async def pause_routine(routine_id: str, on: bool = False):
    if not store.set_routine_enabled(routine_id, on):
        raise HTTPException(404, "no such routine")
    return {"id": routine_id, "enabled": on}


@app.get("/api/watchers")
async def watchers():
    """Every standing rule, and what has happened because of them."""
    return {"watchers": store.list_watchers(), "digest": watch.digest()}


@app.delete("/api/watchers/{watcher_id}")
async def remove_watcher(watcher_id: str):
    if not store.get_watcher(watcher_id):
        raise HTTPException(404, "no such watcher")
    store.delete_watcher(watcher_id)
    return {"removed": watcher_id}


@app.post("/api/watchers/{watcher_id}/pause")
async def pause_watcher(watcher_id: str, on: bool = False):
    """Pausing rather than deleting. A rule you are unsure about should be
    stoppable without losing how it was set up."""
    if not store.set_watcher_enabled(watcher_id, on):
        raise HTTPException(404, "no such watcher")
    return {"id": watcher_id, "enabled": on}


@app.post("/api/digest/seen")
async def digest_seen():
    """Mark what happened as read. Called when the user has actually looked."""
    runs = store.list_runs(limit=100, unseen_only=True)
    store.mark_runs_seen([r["id"] for r in runs])
    return {"cleared": len(runs)}


@app.get("/api/approvals")
async def approvals():
    """Questions unattended work stopped to ask, waiting to be answered in one pass."""
    return {"approvals": store.open_approvals()}


@app.post("/api/approvals/{approval_id}")
async def decide(approval_id: int, req: ApprovalDecision):
    """Answer one held question, and let the run it belongs to carry on.

    The run is resumed through exactly the same path a live confirmation takes.
    An approval that executed by a different route would be a second, less
    tested way to write to the user's files.
    """
    item = store.get_approval(approval_id)
    if item is None:
        raise HTTPException(404, "no such approval")
    if item["decided_at"]:
        raise HTTPException(409, "that one has already been answered")

    session = harness.get_session(item["session_id"])
    if session.pending is None:
        store.decide_approval(approval_id, "stale")
        raise HTTPException(409, "the run this belonged to is no longer waiting")

    store.decide_approval(approval_id, "approved" if req.approved else "declined")
    result = await harness.resolve_pending(
        session, session.pending.id, req.approved, req.remember)
    session.save()

    # The run may have hit a second gate; if so it goes back on the queue rather
    # than silently ending half-done.
    if result.get("pending"):
        gate = result["pending"]
        store.enqueue_approval(item["run_id"], item["session_id"], gate["tool_name"],
                               gate, gate.get("reason") or "")
        store.finish_run(item["run_id"], "waiting",
                         f"stopped again to ask about {gate['tool_name']}")
    else:
        changed = [e for e in result["events"] if e.get("type") == "changes"]
        summary = "; ".join(c["summary"] for c in changed)
        store.finish_run(item["run_id"],
                         "done" if req.approved else "declined",
                         summary or ("you declined it" if not req.approved
                                     else "it finished and changed nothing"))
    return {"events": result["events"], "pending": result.get("pending")}


@app.post("/api/redo")
async def redo(req: UndoRequest):
    """Put back what an undo took away.

    Undo without redo is a trap rather than a safety net -- one misclick and the
    work is gone, which makes people hesitate before pressing the very button
    that exists so they need not hesitate.
    """
    if req.entry_id is not None:
        entry = store.undone_entry(req.entry_id)
        if entry is None:
            raise HTTPException(404, "nothing to put back for that change")
        entries, changes = [entry["id"]], entry["changes"]
    else:
        target = store.last_undone(req.session_id or "")
        if not target:
            raise HTTPException(404, "nothing to redo")
        entries, changes = target["entries"], target["changes"]

    result = journal.reapply(changes)
    store.mark_redone(entries)
    return {
        "restored": result["restored"],
        "skipped": result["skipped"],
        "summary": journal.describe(changes),
    }


@app.post("/api/undo")
async def undo(req: UndoRequest):
    """Put the workspace back the way it was before a turn, or before one entry.

    Reversal is applied newest-first so that a file touched twice ends up at the
    state it had before the earliest of those touches. Files the user has since
    edited themselves are left alone and named in the response: undoing the
    assistant must never quietly discard someone's own work on top of it.
    """
    if req.entry_id is not None:
        entries = [e for e in store.list_changes(None, limit=500) if e["id"] == req.entry_id]
        if not entries:
            raise HTTPException(404, "no such change, or it was already undone")
    else:
        session_id = req.session_id or ""
        target = store.last_undoable(session_id)
        if not target:
            raise HTTPException(404, "nothing to undo")
        entries = store.entries_for_turn(session_id, target["turn"])

    changes = [c for e in entries for c in e["changes"]]
    result = journal.restore(changes)
    store.mark_undone([e["id"] for e in entries])
    return {
        "restored": result["restored"],
        "skipped": result["skipped"],
        "summary": journal.describe(changes),
    }


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    """Take a file from the user, store it, and read what can be read."""
    try:
        return files.save_upload(file.filename or "upload", await file.read())
    except ToolError as exc:
        raise HTTPException(400, str(exc))


# -------------------------------------------------------------------- acting

@app.post("/api/chat")
async def chat(req: ChatRequest):
    session = harness.get_session(req.session_id)
    if session.pending is not None:
        raise HTTPException(409, "a pending action must be confirmed or cancelled first")
    if not req.message.strip():
        raise HTTPException(400, "empty message")
    session.pending_images = list(req.images or [])
    result = await harness.run_turn(session, req.message.strip())
    return {"session_id": session.id, **result}


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    """The same turn as /api/chat, delivered as it happens.

    One code path produces both: `run_turn` takes an `emit` callback and the
    collected endpoint simply passes None. A separate streaming implementation
    would be a second place for the rules to drift out of agreement.
    """
    session = harness.get_session(req.session_id)
    if session.pending is not None:
        raise HTTPException(409, "a pending action must be confirmed or cancelled first")
    if not req.message.strip():
        raise HTTPException(400, "empty message")
    session.pending_images = list(req.images or [])

    queue: asyncio.Queue = asyncio.Queue()
    # Set by /api/detach. The turn keeps running; only the watching stops.
    detached = asyncio.Event()
    _DETACHABLE[session.id] = detached

    async def emit(event: dict) -> None:
        await queue.put(event)

    async def run() -> None:
        started = time.time()
        try:
            result = await harness.run_turn(session, req.message.strip(), emit=emit)
            if detached.is_set():
                # Nobody is watching any more, so the outcome goes where
                # unattended outcomes go: the digest, with everything it changed.
                _record_detached(session, result, started)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # never leave the client hanging on a bug
            await queue.put({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
            if detached.is_set():
                store.finish_run(_job_id(session), "failed", str(exc)[:400])
        finally:
            _DETACHABLE.pop(session.id, None)
            await queue.put(None)

    def frame(event: dict) -> str:
        return "data: " + json.dumps(event) + "\n\n"

    async def events():
        yield frame({"type": "session", "session_id": session.id})
        task = asyncio.create_task(run())
        stopped = False
        try:
            while True:
                getter = asyncio.ensure_future(queue.get())
                waiter = asyncio.ensure_future(detached.wait())
                done, _ = await asyncio.wait({getter, waiter},
                                             return_when=asyncio.FIRST_COMPLETED)
                if waiter in done and getter not in done:
                    # Detached: stop watching, leave the work running.
                    getter.cancel()
                    yield frame({"type": "detached",
                                 "note": "still running — it will appear in the "
                                         "digest when it finishes"})
                    break
                waiter.cancel()
                event = getter.result()
                if event is None:
                    break
                yield frame(event)
        except asyncio.CancelledError:
            # The client went away -- almost always because Stop was pressed.
            # Cancelling the task propagates into the httpx request, so the model
            # actually stops generating rather than finishing into a void.
            stopped = True
            raise
        finally:
            # A detached turn is the one case where the task outlives its
            # request. Cancelling it here is exactly what "leave it running"
            # asks us not to do.
            if not detached.is_set():
                task.cancel()
            if stopped:
                # Whatever was said before the stop stays in the conversation, so
                # the next turn continues from what the user actually saw.
                session.save()
        yield frame({"type": "done"})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store",
                                      "X-Accel-Buffering": "no"})


@app.post("/api/detach")
async def detach(req: DetachRequest):
    """Stop watching a turn that is taking a while; let it finish on its own.

    The alternative offered today is Stop, which throws the work away. Twenty
    minutes of work should not hold a conversation hostage, and it should not
    have to be abandoned to get the conversation back either.
    """
    event = _DETACHABLE.get(req.session_id)
    if event is None:
        raise HTTPException(404, "nothing is running in that conversation")
    session = harness.get_session(req.session_id)
    store.start_run(req.session_id, session.title() or "Background work",
                    req.session_id, kind="job")
    event.set()
    return {"detached": req.session_id}


@app.post("/api/confirm")
async def confirm(req: ConfirmRequest):
    session = harness.get_session(req.session_id)
    result = await harness.resolve_pending(
        session, req.action_id, req.approved, remember=req.remember
    )
    # The usage travels with the answer here as it does on the streaming path.
    # Without it, anything the resumed turn changed about the conversation --
    # notably that it is now online -- was invisible until the page was
    # reloaded, which is exactly when the user is no longer looking for it.
    return {"session_id": session.id, "usage": harness.usage(session), **result}


@app.post("/api/pin")
async def pin(req: PinRequest):
    """Escape hatch for deliberate experiments. Not part of the daily path."""
    session = harness.get_session(req.session_id)
    session.pinned_model = req.model or None
    return {"session_id": session.id, "pinned_model": session.pinned_model}


@app.post("/api/probe")
async def run_probe(session_id: str | None = None, model: str | None = None):
    session = harness.get_session(session_id)
    target = model or session.model
    session.capabilities = await probe.run_probe(target)
    _probe_results[target] = session.capabilities
    session.save()
    return {"session_id": session.id, "model": target, "capabilities": session.capabilities}


# --------------------------------------------------------------------- static

NO_CACHE = {"Cache-Control": "no-store"}


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html", headers=NO_CACHE)


class NoCacheStatic(StaticFiles):
    """Serve the frontend uncached; a stale app.js after an edit is pure confusion."""

    def is_not_modified(self, response_headers, request_headers) -> bool:
        return False

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers.update(NO_CACHE)
        return response


app.mount("/static", NoCacheStatic(directory=WEB_DIR), name="static")

# The workspace, served as ordinary paths, so relative images and stylesheets
# inside a generated page resolve. The page itself renders in a sandboxed frame
# with an opaque origin, so this is a source of files to it and nothing more.
app.mount("/workspace", NoCacheStatic(directory=WORKSPACE), name="workspace")


def main() -> None:
    import uvicorn

    from .config import HOST, PORT

    print(f"Workspace: {WORKSPACE}")
    print(f"Open http://{HOST}:{PORT}")
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
