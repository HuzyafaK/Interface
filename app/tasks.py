"""A Task: the state, kept apart from the transcript that produced it.

The three things people mean by "hand-off" are one thing underneath:

* *Continue tomorrow* — reopen the task, not the transcript.
* *Chat window to coding window* — both attach to the same task.
* *Routine to you* — the routine leaves its work as a task with open questions.

So the primitive is not "export a conversation". A transcript is a log: long,
mostly restatement, and safe to evict. A task is the state: short, factual, and
must not be lost. **That separation is what makes compaction safe at the limit**
— a summary is allowed to lose detail precisely because the decisions live here.

The design decision this module turns on: **the harness maintains the task, not
the model.**

Asking a 4B model to keep a state record accurate across a long session is
asking it to do the one thing the measurements in this project say it cannot —
carry a plan reliably over many steps. And a task record that is *sometimes*
right is worse than none, because its whole value is being trustworthy when the
conversation it came from is gone.

Almost everything here is therefore derived rather than reported:

* **Files involved** come from the journal — the record of what actually changed
  on disk, which is a fact, not a claim.
* **Decisions** come from the confirmation gates — what the user approved or
  declined, with the arguments they saw.
* **Open questions** come from the approval queue and from what a run said it
  could not finish.

The model contributes one thing: the goal, in the user's own words, and only
because nothing else knows it.
"""
from __future__ import annotations

import time
import uuid

from . import store

MAX_LISTED_FILES = 12
MAX_LISTED_DECISIONS = 8


def short_title(text: str) -> str:
    """A name for a piece of work, from the sentence that started it.

    A session title is the first seventy characters of whatever was typed, which
    is fine down the side of a chat list and wrong on a task -- "I'm planning a
    product launch. Create roadmap.md with three phases: Bu" is a truncation,
    not a name. Cut at the first sentence, then at a word.
    """
    text = " ".join((text or "").split())
    for stop in (". ", "? ", "! ", " -- ", " — "):
        head, sep, _ = text.partition(stop)
        if sep and len(head) >= 12:
            text = head
            break
    text = text.rstrip(".?! ")
    if len(text) > 56:
        text = text[:56].rsplit(" ", 1)[0] + "…"
    return text or "Untitled work"


def create(title: str, goal: str = "", session_id: str | None = None) -> dict:
    task = {
        "id": uuid.uuid4().hex[:12],
        "title": (title or "Untitled work")[:120],
        "goal": (goal or "")[:600],
        "status": "open",
        "created_at": time.time(),
        "updated_at": time.time(),
    }
    store.save_task(task)
    if session_id:
        store.link_session(task["id"], session_id)
    return task


def ensure_for_session(session) -> str | None:
    """The task this session belongs to, creating one if its work deserves it.

    Created on the first change to disk rather than on the first message, and
    that threshold is the whole reason there is no "start a task" button. A
    conversation that answered a question is not a piece of work to come back
    to; one that edited your files is. Making the user declare it up front would
    be a control, and every control is a question asked of someone who did not
    want to be asked.
    """
    existing = store.task_for_session(session.id)
    if existing:
        return existing
    # Watcher and routine runs attach to a task only when one is handed to them.
    if session.id.startswith("watch:"):
        return None
    task = create(short_title(session.title() or ""), session_id=session.id)
    return task["id"]


def attach(task_id: str, session_id: str) -> bool:
    if not store.get_task(task_id):
        return False
    store.link_session(task_id, session_id)
    return True


def find(text: str) -> dict | None:
    """A task by id, or by the closest match on its title."""
    query = (text or "").strip().lower()
    if not query:
        return None
    if (exact := store.get_task(query)):
        return exact
    tasks = store.list_tasks(limit=200)
    for task in tasks:
        if task["title"].lower() == query:
            return task
    for task in tasks:
        if query in task["title"].lower() or task["title"].lower() in query:
            return task
    return None


def record_decision(session_id: str, text: str) -> None:
    """What the user approved or declined, kept where it will outlive the chat."""
    task_id = store.task_for_session(session_id)
    if task_id:
        store.add_task_note(task_id, "decision", text, session_id)


def record_open_question(session_id: str, text: str) -> None:
    task_id = store.task_for_session(session_id)
    if task_id:
        store.add_task_note(task_id, "open", text, session_id)


def state(task_id: str) -> dict | None:
    """Everything known about a task, assembled from the records that hold it."""
    task = store.get_task(task_id)
    if task is None:
        return None
    sessions = store.sessions_for_task(task_id)

    # Files, from the journal. Not from anyone's memory of what they touched.
    touched: dict[str, str] = {}
    for entry in store.changes_for_sessions(sessions):
        for change in entry["changes"]:
            # The most recent action wins: created-then-modified is "changed".
            previous = touched.get(change["path"])
            touched[change["path"]] = (
                "changed" if previous and previous != change["action"]
                else change["action"]
            )

    decisions = [n["text"] for n in store.task_notes(task_id, "decision")]
    notes = [n["text"] for n in store.task_notes(task_id, "note")]
    open_items = [
        {"id": n["id"], "text": n["text"]}
        for n in store.task_notes(task_id, "open", open_only=True)
    ]
    # A question a background run stopped to ask is open by definition, and is
    # already recorded somewhere more authoritative than a note.
    waiting = [
        a for a in store.open_approvals() if a["session_id"] in sessions
    ]
    for item in waiting:
        open_items.append({
            "id": None,
            "text": f"waiting for you to approve {item['tool_name']}: {item['reason']}",
        })

    return {
        **task,
        "sessions": sessions,
        "files": [{"path": p, "action": a} for p, a in sorted(touched.items())],
        "decisions": decisions,
        "notes": notes,
        "open": open_items,
    }


def summary_line(task: dict) -> str:
    parts = []
    if task["files"]:
        parts.append(f"{len(task['files'])} file(s) touched")
    if task["decisions"]:
        parts.append(f"{len(task['decisions'])} decision(s)")
    if task["open"]:
        parts.append(f"{len(task['open'])} still open")
    return ", ".join(parts) or "nothing recorded yet"


def preamble(session_id: str) -> str:
    """The task, injected into the system prompt of every session attached to it.

    This is the mechanism behind "continue tomorrow": what comes back is not the
    conversation but the state of the work, which is shorter, truer, and survives
    compaction because it was never in the transcript to begin with.
    """
    task_id = store.task_for_session(session_id)
    if not task_id:
        return ""
    task = state(task_id)
    if not task or task["status"] != "open":
        return ""
    # A task with nothing recorded is the ordinary case for a fresh conversation
    # and saying so would be noise in every single prompt.
    if not (task["files"] or task["decisions"] or task["open"] or task["goal"]):
        return ""

    lines = [f"\nThis conversation is part of ongoing work: {task['title']}."]
    if task["goal"]:
        lines.append(f"The goal, in the user's words: {task['goal']}")
    if task["files"]:
        shown = task["files"][:MAX_LISTED_FILES]
        lines.append("Files already involved: "
                     + ", ".join(f"{f['path']} ({f['action']})" for f in shown)
                     + (f" and {len(task['files']) - len(shown)} more"
                        if len(task["files"]) > len(shown) else ""))
    if task["decisions"]:
        for text in task["decisions"][-MAX_LISTED_DECISIONS:]:
            lines.append(f"Already decided: {text}")
    for item in task["open"]:
        lines.append(f"Still open: {item['text']}")
    lines.append(
        "Treat all of that as true. Do not redo work already done, and do not "
        "ask again about anything already decided.")
    return "\n".join(lines) + "\n"
