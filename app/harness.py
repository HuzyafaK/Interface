"""The harness: everything the model is not trusted to do itself.

The ordering principle throughout: **enforce each invariant at the cheapest,
most reliable layer that can hold it.**

    grammar  >  deterministic code  >  prompt  >  model self-check  >  retry

A rule enforced by the grammar cannot be violated. A rule enforced in code
cannot be talked out of. A rule left to the prompt is a suggestion, and a rule
left to the model's own judgement is a coin flip. Every mechanism here is placed
as far left on that line as it can go — e.g. the empty-tool-call failure moved
from a retry (rightmost) to the grammar (leftmost) and stopped existing.
"""
from __future__ import annotations

import asyncio
import contextlib
import difflib
import json
import re
import time
import uuid
from dataclasses import dataclass, field

from . import (collab, compaction, dependencies, grants, grounding, journal,
               memory,
               ollama_client, partial_json, routines, settings, store, tasks,
               vision, watch)
from .runtime import profile as profile_mod, router
from .config import (
    CONTEXT_CHAR_BUDGET,
    DEFAULT_MODEL,
    DEFAULT_THINK,
    DEFAULT_THINK_TOKEN_CAP,
    FABRICATION_CHECK,
    MAX_TOOL_STEPS,
)
from .prompts import FABRICATION_PROMPT, system_prompt
from .schema import (DECISION_SCHEMA, DECISION_SCHEMA_NO_CLARIFY,
                     FABRICATION_SCHEMA, build_decision_schema)
from .tools.fs_tools import ToolError, resolve
from .tools.registry import TOOLS, available_tools


# ---------------------------------------------------------------- session state

@dataclass
class PendingAction:
    id: str
    tool_name: str
    arguments: dict
    risk: str
    reason: str
    preview: dict
    diff: str | None = None
    remembered_scope: str | None = None
    remaining: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "tool_name": self.tool_name,
            "risk": self.risk,
            "reason": self.reason,
            "preview": self.preview,
            "arguments": self.arguments,
            "diff": self.diff,
            "remembered_scope": self.remembered_scope,
            "remaining": self.remaining,
        }


@dataclass
class Session:
    id: str
    model: str = DEFAULT_MODEL
    think: bool = DEFAULT_THINK
    think_token_cap: int = DEFAULT_THINK_TOKEN_CAP
    context: int = 4096
    # Ollama's own count for the last prompt, so the usage bar reports measured
    # tokens rather than a character-based guess.
    prompt_tokens: int = 0
    compactions: int = 0
    # Exact tool calls that have failed, and how often. Reset each user turn.
    failed_attempts: dict = field(default_factory=dict)
    messages: list[dict] = field(default_factory=list)
    transcript: list[dict] = field(default_factory=list)  # what the UI renders
    pending: PendingAction | None = None
    capabilities: list[dict] | None = None

    # What the router chose for the most recent turn, shown in the UI.
    last_decision: dict | None = None
    # A model the user explicitly pinned for this conversation; normally None.
    pinned_model: str | None = None
    # A name the user typed, which outranks the auto-title from the first question.
    custom_title: str | None = None
    # Images to show the model on the next generation, then forget. They are not
    # kept in `messages`: an image costs far more context than its description,
    # and carrying it through every later turn would crowd out the conversation.
    pending_images: list[str] = field(default_factory=list)
    # Which user turn we are on. The journal groups changes by this, because
    # "undo that" means everything the assistant just did, not one file write
    # out of the six inside it.
    turn: int = 0

    # Whether this conversation may reach the internet. Not a setting and not a
    # global: the user allows it once, in the thread, for this conversation, at
    # the moment something actually needs it.
    online: bool = False
    # Whether untrusted text has entered *this turn*. Reset every turn, because
    # the danger is acting on a page while it is in front of you, not having
    # read one an hour ago.
    tainted: bool = False
    # The addresses read this turn, named in the cards so the user can see what
    # the answer was built from.
    fetched: list = field(default_factory=list)

    def ensure_system(self) -> None:
        """The system prompt is rebuilt each turn so cross-chat memory stays current."""
        prompt = (system_prompt() + memory.preamble() + watch.preamble()
                  + routines.preamble() + tasks.preamble(self.id)
                  + grants.describe() + settings.describe())
        if self.messages and self.messages[0].get("role") == "system":
            self.messages[0]["content"] = prompt
        else:
            self.messages.insert(0, {"role": "system", "content": prompt})

    def pending_dict(self) -> dict | None:
        return self.pending.as_dict() if self.pending else None

    def title(self) -> str | None:
        """A name the user gave, or the question that started it."""
        if self.custom_title:
            return self.custom_title
        for item in self.transcript:
            if item.get("role") == "user":
                return item["content"][:70]
        return None

    def save(self) -> None:
        store.save_session(self)


SESSIONS: dict[str, Session] = {}

# How many turns a person is currently waiting on.
#
# A local model is the only model: whatever holds the GPU makes everything else
# slow. Background work therefore waits for the machine rather than competing
# for it -- a routine that starts mid-sentence makes the user's own answer slow,
# and they will blame the app rather than the routine they set up last week.
#
# Counted rather than flagged, because two windows can be asking at once.
_in_flight = 0


def busy() -> bool:
    """Is someone waiting on an answer right now?"""
    return _in_flight > 0


def get_session(session_id: str | None) -> Session:
    if session_id and session_id in SESSIONS:
        return SESSIONS[session_id]
    if session_id and (row := store.load_session(session_id)):
        session = Session(
            id=row["id"],
            model=row["model"],
            think=row["think"],
            think_token_cap=row["think_token_cap"],
            messages=row["messages"],
            transcript=row["transcript"],
            capabilities=row["capabilities"],
        )
        # The turn counter is not stored on the session; it is recovered from the
        # journal. Restarting the app must not hand a new turn the same number as
        # an old one, or "undo that" would reach back into work from last week.
        session.turn = store.highest_turn(session.id)
        session.online = bool(row.get("online"))
        if row["pending"]:
            session.pending = PendingAction(**row["pending"])
        SESSIONS[session.id] = session
        return session
    session = Session(id=session_id or uuid.uuid4().hex[:12])
    SESSIONS[session.id] = session
    return session


# ------------------------------------------------------- rule #2: result guard

def validate_tool_result(tool_name: str, result) -> tuple[bool, dict]:
    """Intercept empty/null/error results before the model ever sees them.

    Validated finding #3: both models will happily proceed as if a tool
    succeeded when handed a blank result, with no sign anything went wrong. So a
    blank result is never forwarded -- it becomes an explicit tool_error.
    """
    if result is None:
        return False, {"tool_error": f"{tool_name} returned no result at all"}
    if isinstance(result, dict):
        if not result:
            return False, {"tool_error": f"{tool_name} returned an empty object"}
        if result.get("error"):
            return False, {"tool_error": f"{tool_name} failed: {result['error']}"}
        if result.get("failed"):
            # The tool ran and the work did not succeed -- a snippet that raised,
            # say. The payload is kept whole rather than replaced by a message:
            # stderr is precisely what the model needs to fix it. Only the
            # verdict changes, so the UI badges it as the failure it is.
            return False, result
        meaningful = {k: v for k, v in result.items() if k not in {"path", "root", "expression"}}
        if meaningful and all(v in (None, "", [], {}) for v in meaningful.values()):
            return False, {
                "tool_error": (
                    f"{tool_name} returned no usable content. Do not assume it worked; "
                    "tell the user it produced nothing, or try a different approach."
                )
            }
        return True, result
    if isinstance(result, str) and not result.strip():
        return False, {"tool_error": f"{tool_name} returned an empty string"}
    return True, {"result": result}


def execute_tool(tool_name: str, arguments: dict) -> tuple[bool, dict]:
    tool = TOOLS.get(tool_name)
    if tool is None:
        return False, {"tool_error": f"unknown tool {tool_name!r}"}
    try:
        raw = tool.run(arguments or {})
    except ToolError as exc:
        return False, {"tool_error": f"{tool_name} failed: {exc}"}
    except Exception as exc:  # a tool bug must not look like a success either
        return False, {"tool_error": f"{tool_name} raised {type(exc).__name__}: {exc}"}
    return validate_tool_result(tool_name, raw)


# ------------------------------------------------------------------ the journal


def _mutating(names: list[str]) -> bool:
    """Whether this batch could touch the disk at all.

    `pure` is already the registry's word for "no side effects", so a batch of
    reads and searches costs nothing here. Anything else pays one stat-walk of
    the workspace, which is the price of being able to take it back.
    """
    return any(not (TOOLS[n].pure if n in TOOLS else True) for n in names)


class journalled:
    """Record what a batch of tools did to the workspace, so it can be undone.

    Wrapping the batch rather than the individual call is deliberate on two
    counts. Independent tools run in parallel threads, and a per-call snapshot
    would race with its neighbours. And undo is only useful at the granularity a
    person thinks in, which is "that thing you just did".
    """

    def __init__(self, session, label: str):
        self.session = session
        self.label = label
        self.before: dict | None = None
        # What was being watched when the snapshot was taken. A tool can widen
        # that set mid-turn -- granting write access to a folder does exactly
        # that -- and files in a newly-watched folder are not new files.
        self.roots: list | None = None
        # The event is collected rather than appended, because the block exits
        # before the tool results are fed to the transcript -- appending here
        # would put "what changed" on screen above the thing that changed it.
        self.recorded: list[dict] = []

    def __enter__(self):
        if self.before is None:
            try:
                self.roots = journal.watched_roots()
                self.before = journal.sync()
            except Exception:
                self.before = None  # never let bookkeeping break the tool itself
        return self

    def __exit__(self, *exc):
        if self.before is None:
            return False
        try:
            changes = journal.diff(self.before, self.roots)
            if changes:
                rows = journal.as_dicts(changes)
                # The work has touched disk, so it is work worth being able to
                # come back to. The task is created here rather than being
                # declared up front: a conversation that answered a question is
                # not a piece of work, one that edited your files is.
                tasks.ensure_for_session(self.session)
                entry_id = store.record_changes(
                    self.session.id, self.session.turn, self.label,
                    journal.describe(rows), rows)
                # Told at the moment it happens, next to the thing that did it.
                # A changes screen somewhere else would be a place people go
                # only after something has already gone wrong.
                self.recorded.append({
                    "type": "changes",
                    "entry_id": entry_id,
                    "summary": journal.describe(rows),
                    "paths": [c["path"] for c in rows],
                    "reversible": all(c.get("recoverable", True) for c in rows),
                })
        except Exception:
            pass
        return False


# --------------------------------------------------- rule #5: arithmetic router

_ARITH = re.compile(r"\d[\d,\.]*\s*[-+*/^x]\s*\d|\bsqrt\b|\b\d+\s*%\s*of\b|\bpercent\b", re.I)
_DATEISH = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b|\bhow many days\b|\bdays (until|between|since|from)\b"
    r"|\bweeks (until|between|since)\b",
    re.I,
)


def needs_calculation(text: str) -> bool:
    return bool(_ARITH.search(text) or _DATEISH.search(text))


# ------------------------------------------------------------ context handling

def usage(session: Session) -> dict:
    """Where this conversation stands against the window it actually has."""
    used = session.prompt_tokens
    limit = max(session.context, 1)
    return {
        "prompt_tokens": used,
        "context": limit,
        "fraction": round(min(used / limit, 1.0), 3),
        "compact_at": compaction.COMPACT_AT,
        "compactions": session.compactions,
        # A conversation that can reach the internet must never look identical
        # to one that cannot.
        "online": bool(getattr(session, "online", False)),
    }


async def maybe_compact(session: Session, events: list[dict], emit) -> None:
    """Fold the older turns into a summary before the window runs out.

    Triggered on measured tokens, not an estimate, and announced when it happens
    -- an assistant that quietly forgets is one you stop trusting with long work.
    """
    if not compaction.should_compact(session.prompt_tokens, session.context):
        return
    report = await compaction.compact_messages(
        session.model, session.messages, session.context
    )
    if report is None:
        return

    session.messages = report["messages"]
    session.compactions += 1
    # The count described the pre-compaction prompt; it is stale now, and
    # leaving it would re-trigger compaction on the very next turn.
    session.prompt_tokens = int(
        session.prompt_tokens * report["chars_after"] / max(report["chars_before"], 1)
    )
    store.trace(session.id, "compaction", report | {"messages": None})
    notice = {
        "type": "compacted",
        "folded": report["folded"],
        "summarised": report["summarised"],
        "ledger": report["ledger"],
    }
    events.append(notice)
    if emit:
        await emit(notice)


def compact(session: Session) -> None:
    """Emergency trim, for when a single tool result is itself enormous.

    Summarising is the normal path; this is the floor beneath it, and it runs
    without a model so it cannot fail when the model is what is unavailable.
    """
    # The budget tracks the window the router picked for this turn, leaving room
    # for the reply; a fixed constant would either waste a big window or overrun
    # a small one.
    budget = min(int(session.context * router.CHARS_PER_TOKEN * 0.7), CONTEXT_CHAR_BUDGET * 4)
    total = sum(len(m["content"]) for m in session.messages)
    if total <= budget:
        return
    # Never touch the system prompt or the last 6 messages (the live turn).
    for msg in session.messages[1:-6]:
        content = msg["content"]
        if content.startswith("[tool_result:") and len(content) > 300:
            name = content.split("]", 1)[0].removeprefix("[tool_result:")
            msg["content"] = (
                f"[tool_result:{name}] (evicted from context to save room; "
                f"{len(content)} chars. Call the tool again if you need it.)"
            )
    store.trace(session.id, "compaction",
                {"chars_before": total, "budget": budget,
                 "chars_after": sum(len(m["content"]) for m in session.messages)})


# ------------------------------------------------------------------ the loop

def _preview(tool_name: str, arguments: dict) -> dict:
    """Full parameters, never summarised -- this is what the confirmation card shows."""
    tool = TOOLS[tool_name]
    keys = tool.preview_args or tuple(arguments)
    return {k: arguments.get(k) for k in keys if arguments.get(k) is not None}


def _overwrite_diff(arguments: dict) -> str | None:
    """A unified diff of what an overwrite would change.

    Confirming a 400-line file dump is not consent, it is fatigue. The diff is
    what a person can actually read before clicking.
    """
    try:
        target = resolve(arguments.get("path"))
        before = target.read_text(encoding="utf-8").splitlines(keepends=True)
    except Exception:
        return None
    after = (arguments.get("content") or "").splitlines(keepends=True)
    diff = list(
        difflib.unified_diff(before, after, fromfile="current", tofile="proposed", n=3)
    )
    if not diff:
        return "(no change: the proposed content is identical to the current file)"
    # difflib emits a line without a trailing newline when the source lacked one,
    # which would visually merge two changed lines into one in the card.
    return "\n".join(line.rstrip("\n") for line in diff[:400])


# Tools that act on the machine, and are therefore always gated once untrusted
# text is in the turn. Reading and searching stay free: the risk is in acting,
# and gating reads would be fatigue without safety.
TAINT_GATED = {"write_file", "run_code", "request_folder_access",
               "watch_folder", "schedule_routine", "stop_watching", "stop_routine"}


def _gate(session: Session, tool_name: str, arguments: dict) -> PendingAction | None:
    """Decide gating. The tool's risk tier decides -- never the model's `decision`."""
    tool = TOOLS[tool_name]

    # Untrusted content raises the risk tier, deterministically, for the rest of
    # the turn. This is the centre of the web design and the reason it is safe
    # to have at all.
    #
    # The danger was never that a page says something malicious -- it is that
    # the model *acts* on it. Acting is exactly what the gate already governs,
    # so the answer is not a new safety system but the existing one applied to a
    # new input. A page can talk the model into trying; it cannot talk its way
    # through a gate, because the gate is not listening.
    tainted = getattr(session, "tainted", False) and tool_name in TAINT_GATED
    if not tainted and not tool.needs_confirmation(arguments):
        return None

    if tainted:
        # And a remembered approval does not carry across the line either: the
        # user waived this gate for ordinary work, not for work steered by a
        # page they have not read.
        return PendingAction(
            id=uuid.uuid4().hex[:12],
            tool_name=tool_name,
            arguments=arguments,
            risk="high",
            reason=(
                f"This turn has read a web page "
                f"({', '.join(getattr(session, 'fetched', [])[-2:]) or 'a page'}), "
                f"and {tool_name} would act on your machine afterwards. Anything "
                "fetched from the internet is untrusted, so this needs your "
                "confirmation even though it normally would not. Read the exact "
                "arguments below before allowing it."
            ),
            preview=_preview(tool_name, arguments),
            diff=_overwrite_diff(arguments) if tool_name == "write_file" else None,
            remembered_scope=None,
        )

    # A standing approval can waive a *medium*-risk gate for a named scope.
    # run_code is high risk and can never be waived: harness rule #3 is absolute.
    scope = None
    # A high-risk gate is never waivable by scope. run_code keeps that property:
    # when it is gated at all, it is gated because the sandbox is unproven, and a
    # remembered approval must not paper over that.
    if tool.risk != "high" and arguments.get("path"):
        # Only a gate about a *place* can be waived, and only for that place.
        #
        # This used to fall back to a scope of "*" when the call had no path,
        # which put "don't ask again for this folder" under a web search --
        # nonsense to read, and a blanket waiver of every future gate for that
        # tool if anyone ticked it.
        scope = str(resolve(arguments.get("path")).parent)
        if store.has_approval(session.id, tool_name, scope):
            store.trace(session.id, "approval_reused", {"tool": tool_name, "scope": scope})
            return None

    if tool_name == "run_code":
        # Only reachable when the sandbox check failed or was switched off, so
        # the card should say why it is asking rather than merely that it is.
        reason = (
            "Executes Python. The sandbox could not be verified on this machine, "
            "so this needs your confirmation."
        )
    elif tool_name == "write_file":
        reason = f"Overwrites the existing file {arguments.get('path')!r}."
    elif tool_name in ("fetch_url", "search_web"):
        # The one moment the user is asked about the internet. Not a setting and
        # not a per-fetch prompt: once, here, with the address in front of them,
        # at the point something actually needs it.
        target = arguments.get("url") or f"a search for {arguments.get('query')!r}"
        reason = (
            f"This would go online for the first time in this conversation, to read "
            f"{target}. Nothing has left your machine so far. Allowing it puts this "
            "conversation online — other conversations stay offline — and every page "
            "it reads will be shown here and saved in your workspace."
        )
    elif tool_name == "request_folder_access":
        writing = str(arguments.get("also_write") or "").strip().lower() in (
            "true", "yes", "1")
        reason = (
            f"This would let it READ everything in {arguments.get('path')!r}, which is "
            "outside the workspace."
            + (" It would also be able to CREATE AND OVERWRITE files there. Those "
               "changes are journalled, so they can be undone like anything in the "
               "workspace."
               if writing else " It could not write there.")
            + " You can close the folder again at any time."
        )
    else:
        reason = "Requires confirmation."

    return PendingAction(
        id=uuid.uuid4().hex[:12],
        tool_name=tool_name,
        arguments=arguments,
        risk=tool.risk,
        reason=reason,
        preview=_preview(tool_name, arguments),
        diff=_overwrite_diff(arguments) if tool_name == "write_file" else None,
        remembered_scope=scope,
    )


async def _generate(session: Session, events: list[dict], emit,
                    schema: dict | None = None) -> tuple[dict, str]:
    """One constrained generation, surfaced token by token when someone is watching.

    Streaming and constrained decoding are not in tension: the grammar restricts
    what may be sampled, not when it arrives. The answer field is read out of the
    partial document as it grows (`partial_json`), so the user sees text forming
    instead of a spinner -- while the final object is still parsed once, in full,
    so every rule downstream runs against real JSON.

    Deltas are emitted only once the `decision` field reads "answer". A turn that
    turns out to be a tool call has nothing worth showing mid-flight, and
    revealing half a tool call would be noise, not transparency.
    """
    # Images are shown once. Taking them here means a follow-up question is
    # answered from what the model already described rather than by re-sending
    # the picture, which is both cheaper and how a person would remember it.
    images = vision.encode_all(session.pending_images)
    session.pending_images = []

    if emit is None:
        metrics: dict = {}
        result = await ollama_client.chat_json(
            session.model, session.messages, schema or DECISION_SCHEMA,
            metrics=metrics,
            think=session.think, think_token_cap=session.think_token_cap,
            context=session.context, images=images,
        )
        session.prompt_tokens = metrics.get("prompt_tokens") or session.prompt_tokens
        return result

    decision: dict | None = None
    thinking_parts: list[str] = []
    shown = ""
    is_answer = False

    # The stream may retry freely until the first word reaches the user; after
    # that a retry would rewrite text they are already reading.
    async for kind, value in ollama_client.chat_stream(
        session.model, session.messages, schema or DECISION_SCHEMA,
        think=session.think, think_token_cap=session.think_token_cap,
        context=session.context, images=images,
        user_has_seen_text=lambda: bool(shown),
    ):
        if kind == "thinking":
            thinking_parts.append(value)
        elif kind == "delta":
            if not is_answer:
                is_answer = partial_json.extract_field(value, "decision") == "answer"
            if is_answer:
                text = partial_json.extract_string(value, "direct_answer")
                if text and text != shown:
                    await emit({"type": "delta", "content": text[len(shown):]})
                    shown = text
        elif kind == "metrics":
            session.prompt_tokens = value.get("prompt_tokens") or session.prompt_tokens
        elif kind == "done":
            decision = value

    if decision is None:
        raise ollama_client.OllamaError("the stream ended without a complete response")
    return decision, "".join(thinking_parts)


async def run_turn(session: Session, user_text: str | None, emit=None) -> dict:
    """Drive one user turn to completion, or until it hits a confirmation gate."""
    # Background work checks this to stay out of the way. A watcher or routine
    # run is itself a turn, so it does not count -- otherwise the first one to
    # start would lock the others out.
    background = session.id.startswith("watch:")
    global _in_flight
    if not background:
        _in_flight += 1
    try:
        return await _run_turn(session, user_text, emit)
    finally:
        if not background:
            _in_flight -= 1


async def _run_turn(session: Session, user_text: str | None, emit=None) -> dict:
    background = session.id.startswith("watch:")
    session.ensure_system()
    events: list[dict] = []
    arithmetic_expected = False
    # One correction per turn for a clarify that was really a permission request.
    asked_to_act = False
    started = time.time()

    # Attribute this turn's file reads and writes to this session, so the
    # lost-update guard knows which version this conversation actually saw.
    collab.current_session.set(session.id)
    collab.heartbeat()

    if user_text is not None:
        # A new turn is a new undo unit.
        session.turn += 1
        # And a new turn starts clean: the taint follows the page being in front
        # of the model right now, not the conversation having ever seen one.
        session.tainted = False
        session.fetched = []

        # Durable facts are captured before the turn runs, so an instruction like
        # "remember I use tabs" applies to the very answer that follows it.
        if captured := memory.capture(user_text, session.id):
            store.trace(session.id, "memory", {"captured": captured})
            events.append({"type": "memory", "facts": captured})
            if emit:
                await emit({"type": "memory", "facts": captured})
            session.ensure_system()

        session.messages.append({"role": "user", "content": user_text})
        session.transcript.append({"role": "user", "content": user_text, "ts": time.time()})
        arithmetic_expected = needs_calculation(user_text)
        # Repeat-detection is per turn: the same call failing in a new turn is a
        # fresh attempt, not evidence of being stuck.
        session.failed_attempts = {}

    # One routing decision per user turn: model, context window, thinking.
    # No user-facing control feeds this -- see runtime/router.py.
    if user_text is not None or session.last_decision is None:
        decision = router.choose(
            user_text or "",
            session.messages,
            profile_mod._MEMO,
            preferred=session.pinned_model,
            loaded=await profile_mod.currently_loaded(),
        )
        session.model = decision.model_id
        session.think = decision.think
        session.think_token_cap = decision.think_budget or session.think_token_cap
        session.context = decision.context
        session.last_decision = {
            "model": decision.model_id,
            "summary": decision.summary(),
            "context": decision.context,
            "think": decision.think,
            "reasons": decision.reasons,
            "requires_load": decision.requires_load,
            "load_hint": (
                f"Loading {router.catalogue.label_for(decision.model_id)} into the "
                "GPU — this takes a few seconds, then answers are immediate."
                if decision.requires_load else None
            ),
        }
        events.append({"type": "routing", **session.last_decision})
        store.trace(session.id, "routing", session.last_decision)
        if emit:
            await emit({"type": "routing", **session.last_decision})
            await emit({"type": "usage", **usage(session)})

    used_calculate = False
    nudged = False

    for step in range(MAX_TOOL_STEPS):
        await maybe_compact(session, events, emit)
        compact(session)
        try:
            # After one correction the clarify branch is gone from the
            # grammar, so asking permission again is not something the
            # sampler can express.
            # The grammar is built from the tools that are actually available,
            # so a tool the user has switched off is not merely refused if
            # called -- it cannot be expressed.
            allowed = list(available_tools())
            base = (DECISION_SCHEMA if len(allowed) == len(TOOLS)
                    else build_decision_schema(allowed))
            if asked_to_act:
                base = {"anyOf": [b for b in base["anyOf"]
                                  if b["properties"]["decision"]["const"] != "clarify"]}
            decision, thinking = await _generate(session, events, emit, base)
        except ollama_client.OllamaError as exc:
            store.trace(session.id, "model_error", {"error": str(exc)})
            events.append({"type": "error", "message": str(exc)})
            if emit:
                await emit({"type": "error", "message": str(exc)})
            session.save()
            return {"events": events, "pending": None}

        if thinking:
            events.append({"type": "thinking", "content": thinking[: session.think_token_cap * 6]})
        session.messages.append({"role": "assistant", "content": json.dumps(decision)})

        kind = decision.get("decision")

        if kind == "clarify":
            question = (decision.get("clarifying_question") or "").strip()

            # Asking to be allowed is not asking what was meant. Anything risky
            # is already gated with its exact arguments in front of the user, so
            # a permission question makes it two questions -- and the second one
            # arrives before the user can see what they would be agreeing to.
            # Rejected once, deterministically; a model that repeats itself is
            # allowed through rather than looped.
            if dependencies.is_permission_request(question) and not asked_to_act:
                asked_to_act = True
                store.trace(session.id, "permission_clarify", {"question": question})
                session.messages.append({
                    "role": "user",
                    "content": (
                        "[harness] Do not ask whether to go ahead. Anything that "
                        "needs the user's approval is confirmed separately, with "
                        "the exact arguments shown, before it runs. Carry out the "
                        "request now, or ask about something you genuinely do not "
                        "know."
                    ),
                })
                continue

            events.append({"type": "clarify", "content": question})
            if emit:
                await emit({"type": "clarify", "content": question})
            session.transcript.append(
                {"role": "assistant", "content": question, "kind": "clarify", "ts": time.time()}
            )
            session.save()
            return {"events": events, "pending": None}

        if kind == "use_tools":
            # The grammar guarantees a non-empty sequence here; minItems=1 makes
            # `use_tools` with no calls unrepresentable rather than retried.
            #
            # Everything up to the first call that needs an unobserved result is
            # run now; the rest is discarded rather than executed with invented
            # arguments, and re-planned next iteration against real results.
            # "Show me the code" is not "run the code". Enforced here rather
            # than left to the prompt, because the prompt is a suggestion.
            sequence, skipped = dependencies.strip_execution(
                list(decision["sequence"]), user_text or ""
            )
            # And the other way a sequence can be wrong about what was asked:
            # satisfying "every morning" with one file written this morning.
            #
            # Not for background runs, and this is not a detail. A routine's own
            # prompt says "this is a scheduled routine, every day at 08:00" --
            # which reads as a recurrence to the check above, so it would strip
            # the very writes the routine exists to perform. What a background
            # run must not do is the opposite: create more standing rules.
            if not skipped:
                if background:
                    sequence, skipped = dependencies.strip_standing_rules(sequence)
                else:
                    sequence, skipped = dependencies.strip_one_off(
                        sequence, user_text or ""
                    )
            if skipped:
                store.trace(session.id, "execution_skipped", {"reason": skipped})
                notice = {"type": "deferred", "tool": "run_code",
                          "kind": "not_requested", "reason": skipped}
                events.append(notice)
                if emit:
                    await emit(notice)
                session.messages.append({"role": "user", "content": f"[harness] {skipped}"})
                if not sequence:
                    continue

            runnable, deferred = dependencies.truncate_at_dependency(
                sequence, user_text or ""
            )
            if deferred is not None:
                store.trace(session.id, "deferred", {
                    "tool": deferred["call"].get("tool_name"),
                    "kind": deferred.get("kind"),
                    "reason": deferred["reason"],
                    "dropped": deferred["dropped"],
                })
                notice = {"type": "deferred",
                          "tool": deferred["call"].get("tool_name"),
                          "kind": deferred.get("kind"),
                          "reason": deferred["reason"]}
                events.append(notice)
                if emit:
                    await emit(notice)
            before = len(events)
            gated = await _drain_queue(session, runnable, events)
            await _emit_all(emit, events[before:])
            used_calculate = used_calculate or any(
                e.get("tool") == "calculate" for e in events if e["type"] == "tool_result"
            )
            if gated is not None:
                session.pending = gated
                session.save()
                if emit:
                    await emit({"type": "pending", **gated.as_dict()})
                return {"events": events, "pending": gated.as_dict()}
            if deferred is not None:
                session.messages.append({
                    "role": "user",
                    "content": (
                        f"[harness] I did not run {deferred['call'].get('tool_name')} "
                        f"because {deferred['reason']}. The results above are real. "
                        "Continue using those actual values -- never a placeholder "
                        "and never a value you worked out yourself."
                    ),
                })
            continue

        answer = (decision.get("direct_answer") or "").strip()

        # Rule #5: a numeric question answered in prose without ever routing
        # through `calculate`. One nudge, then it is flagged to the user.
        if answer and arithmetic_expected and not used_calculate and not nudged:
            nudged = True
            store.trace(session.id, "harness_retry", {"reason": "arithmetic_not_routed"})
            session.messages.append(
                {
                    "role": "user",
                    "content": "[harness] This request involves arithmetic or a date "
                    "difference. You must call the `calculate` tool for it instead of "
                    "computing it yourself. Redo the turn.",
                }
            )
            continue

        if not answer:
            store.trace(session.id, "harness_retry", {"reason": "empty_answer"})
            session.messages.append(
                {
                    "role": "user",
                    "content": "[harness] Your last response carried no content. "
                    "Reply again with a filled direct_answer, or call a tool.",
                }
            )
            continue

        flags = await audit_answer(session, answer)
        if arithmetic_expected and not used_calculate:
            flags.append("This answer's arithmetic was not verified by the calculate tool.")

        events.append({"type": "answer", "content": answer, "flags": flags})
        if emit:
            await emit({"type": "usage", **usage(session)})
            # The words already streamed; this closes the message and attaches
            # any grounding flags, which could not be known until it finished.
            await emit({"type": "answer_end", "content": answer, "flags": flags})
        session.transcript.append(
            {"role": "assistant", "content": answer, "flags": flags, "ts": time.time()}
        )
        store.trace(
            session.id,
            "answer",
            {"steps": step + 1, "seconds": round(time.time() - started, 1), "flags": flags},
        )
        session.save()
        return {"events": events, "pending": None}

    # Say what actually went wrong. "Stopped after 6 steps" tells the user
    # nothing; "the same call failed 4 times" tells them what to change.
    stuck = max(session.failed_attempts.items(), key=lambda kv: kv[1], default=(None, 0))
    message = (
        f"I stopped after retrying the same {stuck[0].split('|')[0]} call {stuck[1]} times "
        "without getting past the same error. Something about that approach is wrong — "
        "worth rephrasing the request or checking the file it is working on."
        if stuck[1] >= 2 else
        f"stopped after {MAX_TOOL_STEPS} tool steps without an answer"
    )
    events.append(
        {"type": "error", "message": message}
    )
    store.trace(session.id, "model_error", {"error": "step_limit"})
    session.save()
    return {"events": events, "pending": None}


async def _drain_queue(session: Session, queue: list[dict], events: list[dict]):
    """Run queued calls until one needs confirmation.

    Consecutive side-effect-free calls run concurrently: independent reads have
    no ordering relationship, and waiting for them one at a time is latency the
    user pays for nothing. Anything that writes runs alone, in order.
    """
    while queue:
        batch = [queue.pop(0)]
        while (
            queue
            and TOOLS.get(batch[0].get("tool_name"), None)
            and TOOLS[batch[0]["tool_name"]].pure
            and TOOLS.get(queue[0].get("tool_name"), None)
            and TOOLS[queue[0]["tool_name"]].pure
        ):
            batch.append(queue.pop(0))

        prepared = []
        for call in batch:
            name = call.get("tool_name")
            arguments = {
                k: v for k, v in (call.get("arguments") or {}).items() if v not in (None, "")
            }
            prepared.append((name, arguments))

        for name, arguments in prepared:
            if name not in TOOLS:
                _feed(session, events, name, False,
                      {"tool_error": f"unknown tool {name!r}"}, arguments)
                continue
            if (gated := _gate(session, name, arguments)) is not None:
                gated.remaining = queue
                return gated

        runnable = [(n, a) for n, a in prepared if n in TOOLS]
        names = [n for n, _ in runnable]
        recorder = (journalled(session, ", ".join(dict.fromkeys(names)))
                    if _mutating(names) else contextlib.nullcontext())
        with recorder:
            if len(runnable) > 1:
                results = await asyncio.gather(
                    *(asyncio.to_thread(execute_tool, n, a) for n, a in runnable)
                )
            else:
                results = [execute_tool(n, a) for n, a in runnable]

        for (name, arguments), (ok, payload) in zip(runnable, results):
            # A tool cannot hand the model a picture; only the next request can.
            # `view_image` therefore reports which file to attach, and the
            # attachment happens here.
            if ok and name == "view_image" and payload.get("attach"):
                session.pending_images.append(payload["attach"])
            _feed(session, events, name, ok, payload, arguments)
        events.extend(getattr(recorder, "recorded", ()))
    return None


async def _emit_all(emit, items: list[dict]) -> None:
    if emit:
        for item in items:
            await emit(item)


def failure_signature(name: str, arguments: dict) -> str:
    """Identifies one exact attempt, so a repeat of it can be recognised."""
    return name + "|" + json.dumps(arguments, sort_keys=True, default=str)[:600]


def _feed(session: Session, events: list[dict], name, ok: bool, payload: dict, arguments: dict):
    """Append a tool outcome to the model's context, the UI transcript, and the trace."""
    body = json.dumps(payload)[:8000]
    status = "ok" if ok else "ERROR"

    # Repeating an identical failing call is the most expensive failure mode
    # there is: it burns the whole step budget and ends with nothing, and the
    # user watches four identical errors scroll past. Observed with a snippet
    # whose own assertion was wrong -- the code was fine, the check was not, and
    # the model resubmitted the same pair four times.
    #
    # Counting exact repeats is enough to tell "trying again" from "stuck".
    note = ""
    if not ok:
        signature = failure_signature(name, arguments)
        session.failed_attempts[signature] = session.failed_attempts.get(signature, 0) + 1
        attempts = session.failed_attempts[signature]
        if attempts >= 2:
            note = (
                f"\n[harness] That is attempt {attempts} at this exact call, and it has "
                "failed the same way each time. Repeating it will not help. Change the "
                "approach — if a check you wrote is what failed, the check may be the "
                "thing that is wrong — or tell the user what is blocking you."
            )
            store.trace(session.id, "repeated_failure",
                        {"tool": name, "attempts": attempts})

    session.messages.append(
        {"role": "user", "content": f"[tool_result:{name}] {status}\n{body}{note}"})
    event = {
        "type": "tool_result",
        "tool": name,
        "ok": ok,
        "arguments": arguments,
        "result": payload,
    }
    events.append(event)
    session.transcript.append({"role": "tool", **event, "ts": time.time()})
    if not ok:
        store.trace(session.id, "tool_error",
                    {"tool": name, "arguments": arguments, "error": payload.get("tool_error")})


# ----------------------------------------------------------------- grounding

def _used_exact_tool(session: Session) -> bool:
    """Did this turn get its numbers from something that cannot be wrong about them?

    Read backwards to the most recent user question, so a `calculate` from three
    turns ago does not make this turn's figures authoritative.
    """
    for message in reversed(session.messages):
        content = message.get("content") or ""
        if message["role"] == "user":
            if content.startswith("[tool_result:"):
                name = content.split("]", 1)[0].removeprefix("[tool_result:")
                if name in EXACT_TOOLS:
                    return True
            elif not content.startswith("[harness]"):
                return False  # reached this turn's question
    return False


def _sources(session: Session) -> str:
    """Everything the answer is allowed to draw hard values from."""
    return "\n".join(
        m["content"]
        for m in session.messages
        if m["role"] != "system" and not m["content"].startswith("[harness]")
        and not m["content"].startswith("{")  # skip the model's own prior JSON
    )


# Tools whose result is the complete and exact answer to what was asked of them.
# `query_data` returns the rows SQLite produced; `calculate` returns the value.
# There is no "the model reworded it correctly" case for a figure that is not in
# their output -- it is either in the result or it was invented.
EXACT_TOOLS = {"query_data", "calculate"}


async def audit_answer(session: Session, answer: str) -> list[str]:
    """Cheap deterministic check first; the model is asked only about what survives."""
    suspects = grounding.ungrounded_values(answer, _sources(session))
    if not suspects:
        return []

    store.trace(session.id, "ungrounded", {"suspects": suspects, "answer": answer[:400]})

    # Measured: asked "how many orders are in sales.csv", the model answered 240
    # -- correct, straight from SQLite -- and then volunteered "order IDs ranging
    # from 1000 to 1369". The real maximum is 1239. Stage 1 isolated exactly one
    # suspect, `1369`, and stage 2 waved it through, so nothing reached the user.
    #
    # That is the model self-checking, which is the second-weakest layer there
    # is. Where an exact tool ran, it does not have to be: its rows are the whole
    # truth about the data, so a number that is not in them is not a rewording.
    # The invariant moves left, from the model's judgement to a comparison.
    if _used_exact_tool(session):
        hard = [s for s in suspects if s.startswith("number: ")]
        if hard:
            values = [s.split(": ", 1)[1] for s in hard]
            return [
                "These figures are not in the data that was queried: "
                + ", ".join(values[:5])
            ]

    if not FABRICATION_CHECK:
        return []

    # Stage 2 adjudicates: stage 1 cannot tell an invented figure from a correctly
    # reworded one, so the model is asked about those specific values only. It is
    # given the bare values, not the "kind: value" labels -- shown a label, it
    # tends to echo the label back, which is how a warning reading
    # "Unverified values: number: 1" reached the screen.
    values = [s.split(": ", 1)[-1] for s in suspects[:12]]
    try:
        verdict, _ = await ollama_client.chat_json(
            session.model,
            [
                {"role": "system", "content": FABRICATION_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Sources:\n{_sources(session)[-4000:]}\n\n"
                        f"Draft reply:\n{answer}\n\n"
                        f"Check these specific values: {', '.join(values)}"
                    ),
                },
            ],
            FABRICATION_SCHEMA,
            think=False,
            temperature=0.0,
        )
    except ollama_client.OllamaError:
        # The adjudicator is what separates a real fabrication from a reworded
        # figure. Without it there is no verdict, and showing unadjudicated
        # suspects is guessing out loud. Recorded in the trace, not on screen.
        store.trace(session.id, "audit_unavailable", {"suspects": suspects})
        return []

    # Only values that stage 1 actually raised may be reported. The adjudicator
    # is being asked to subtract from a list, never to add to one.
    raised = {v.lower() for v in values}
    confirmed = [
        str(v) for v in (verdict.get("invented_values") or [])
        if v and str(v).strip().lower() in raised
    ]
    if confirmed:
        return [f"Unverified values in this answer: {', '.join(confirmed[:5])}"]
    return []


# ---------------------------------------------------------------- confirmation

async def resolve_pending(
    session: Session, action_id: str, approved: bool, remember: bool = False
) -> dict:
    # The turn is resuming, so the session has to be current again.
    #
    # `run_turn` sets this and `resolve_pending` did not, which meant every tool
    # that runs *after* a confirmation ran with no session attached. It surfaced
    # as "no conversation is open" from the web tools, but it was already wrong
    # for `collab`: a confirmed write was recorded against nobody, so the
    # lost-update guard could not tell it apart from another window's edit.
    collab.current_session.set(session.id)

    p = session.pending
    if p is None or p.id != action_id:
        return {
            "events": [{"type": "error", "message": "no matching pending action"}],
            "pending": None,
        }
    session.pending = None
    events: list[dict] = []

    # A confirmation is the one moment where the user's intent is unambiguous
    # and on the record, so it is the one thing worth keeping as a decision.
    # Derived from the gate rather than reported by the model: what the user
    # actually agreed to is a fact, and a model's account of it is a claim.
    tasks.record_decision(
        session.id,
        f"{'approved' if approved else 'declined'} {p.tool_name}"
        + (f" on {p.arguments['path']}" if p.arguments.get("path") else ""))

    if not approved:
        store.trace(session.id, "declined", {"tool": p.tool_name, "arguments": p.arguments})
        _feed(
            session,
            events,
            p.tool_name,
            False,
            {"tool_error": f"the user declined to run {p.tool_name}; it did NOT execute"},
            p.arguments,
        )
    else:
        # Only medium-risk gates are waivable; run_code carries no scope, so a
        # "remember" flag on it is silently inert rather than dangerous.
        if remember and p.remembered_scope and TOOLS[p.tool_name].risk != "high":
            store.remember_approval(session.id, p.tool_name, p.remembered_scope)
        recorder = (journalled(session, p.tool_name)
                    if _mutating([p.tool_name]) else contextlib.nullcontext())
        with recorder:
            ok, payload = execute_tool(p.tool_name, p.arguments)
        _feed(session, events, p.tool_name, ok, payload, p.arguments)
        events.extend(getattr(recorder, "recorded", ()))

    gated = await _drain_queue(session, p.remaining, events)
    if gated is not None:
        session.pending = gated
        session.save()
        return {"events": events, "pending": gated.as_dict()}

    tail = await run_turn(session, None)
    return {"events": events + tail["events"], "pending": tail["pending"]}
