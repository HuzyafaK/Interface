"""Tool registry: definitions, argument schemas, risk tiers, confirmation policy.

Each tool carries its own JSON-Schema argument shape. `schema.py` compiles these
into a discriminated union, so the grammar itself enforces that a call named
`read_file` carries a `path` and nothing else — the model cannot emit a
malformed call, rather than being corrected after the fact.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from . import (calc, code_exec, data_query, docs, fs_tools, grant_tools,
               task_tools, watch_tools, web_tools)


@dataclass(frozen=True)
class Arg:
    description: str
    required: bool = True
    type: str = "string"


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    risk: str  # "low" | "medium" | "high"
    args: dict[str, Arg]
    run: Callable[[dict], dict]
    # None -> never gated; True -> always gated; callable -> decided per-arguments
    confirm: bool | Callable[[dict], bool] = False
    preview_args: tuple[str, ...] = field(default_factory=tuple)
    # Tools with no side effects can be run concurrently with each other.
    pure: bool = False

    def needs_confirmation(self, arguments: dict) -> bool:
        if callable(self.confirm):
            return bool(self.confirm(arguments))
        return bool(self.confirm)

    def arg_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {n: {"type": a.type} for n, a in self.args.items()},
            "required": [n for n, a in self.args.items() if a.required],
        }


def _t(**kw) -> dict[str, Arg]:
    return kw


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool(
            name="read_file",
            description="Read a UTF-8 text file from the workspace.",
            risk="low",
            args=_t(path=Arg("workspace-relative path to the file")),
            run=fs_tools.read_file,
            pure=True,
        ),
        Tool(
            name="list_directory",
            description="List the files and folders in a workspace directory.",
            risk="low",
            args=_t(path=Arg("workspace-relative directory, '.' for the workspace root")),
            run=fs_tools.list_directory,
            pure=True,
        ),
        Tool(
            name="search_files",
            description="Find files by FILENAME pattern, recursively.",
            risk="low",
            args=_t(
                pattern=Arg("filename glob such as *.py or notes*"),
                root=Arg("directory to search from, '.' for the workspace root", required=False),
            ),
            run=fs_tools.search_files,
            pure=True,
        ),
        Tool(
            name="view_image",
            description=(
                "Look at an image in the workspace -- a screenshot, a chart, a "
                "photo, a scanned page. Use it whenever the answer depends on "
                "what a picture shows."
            ),
            risk="low",
            args=_t(path=Arg("workspace-relative path to the image")),
            run=fs_tools.view_image,
            pure=True,
        ),
        Tool(
            name="search_workspace",
            description=(
                "Find the most relevant files by MEANING, ranked. Use this when you "
                "do not know the exact wording -- 'where did I write about the "
                "budget'. Give it the user's own words."
            ),
            risk="low",
            args=_t(query=Arg("what you are looking for, in plain words")),
            run=fs_tools.search_workspace,
            pure=True,
        ),
        Tool(
            name="search_content",
            description=(
                "Find an EXACT string or regex inside files, with line numbers. Use "
                "this when you know the precise text, such as a function name. If you "
                "only know roughly what you want, use search_workspace instead."
            ),
            risk="low",
            args=_t(
                pattern=Arg("text or regular expression to look for"),
                root=Arg("directory to search from, '.' for the workspace root", required=False),
                glob=Arg("only search files matching this filename glob", required=False),
            ),
            run=fs_tools.search_content,
            pure=True,
        ),
        Tool(
            name="query_data",
            description=(
                "Answer a question about a spreadsheet or database EXACTLY, using SQL. "
                "Use this for EVERY question about a .csv, .tsv, .xlsx or SQLite file "
                "-- totals, counts, averages, filtering, sorting, grouping. Never read "
                "a data file and work the numbers out yourself; you will get them "
                "wrong. Call it first WITHOUT a query to see the columns and some real "
                "rows, then again with a SELECT against the table called 'data'."
            ),
            risk="low",
            args=_t(
                path=Arg("the .csv, .tsv, .xlsx or SQLite file to query"),
                query=Arg(
                    "a SQL SELECT against the table 'data'. Leave this out on the "
                    "first call to see the columns first.",
                    required=False,
                ),
                sheet=Arg(
                    "which sheet or table to use; the first one is used by default",
                    required=False,
                ),
            ),
            run=data_query.query_data,
            pure=True,
        ),
        Tool(
            name="watch_folder",
            description=(
                "Set up a standing rule that runs automatically whenever a new file "
                "arrives in a folder. Use ONLY when the user asks for something to "
                "happen repeatedly or automatically in future -- 'whenever', 'every "
                "time', 'from now on'. Never use it to do something once."
            ),
            risk="medium",
            args=_t(
                directory=Arg("the folder to watch, relative to the workspace"),
                pattern=Arg("which file names to act on, such as *.pdf or *"),
                instruction=Arg(
                    "what to do with each new file, in one clear sentence"),
                name=Arg("a short name for this rule", required=False),
            ),
            run=watch_tools.watch_folder,
            # Always. A rule that keeps acting after the conversation ends is
            # something the user must see before it exists, not after.
            confirm=True,
            preview_args=("directory", "pattern", "instruction"),
        ),
        Tool(
            name="search_web",
            description=(
                "Search the internet. Use when the answer depends on something you "
                "cannot know -- current events, today's prices, a version released "
                "after your training, a specific page's contents. Do NOT use it for "
                "things you already know, or for anything about the user's own files. "
                "The snippets it returns are not enough to answer from; follow the "
                "best result with fetch_url."
            ),
            risk="medium",
            args=_t(query=Arg("what to search for, as a search query")),
            run=web_tools.search_web,
            confirm=web_tools.needs_permission,
            preview_args=("query",),
            pure=True,
        ),
        Tool(
            name="fetch_url",
            description=(
                "Read one web page. Use after search_web, or when the user names an "
                "address. Only the parts of the page that bear on what you are looking "
                "for come back; the whole page is saved in the workspace."
            ),
            risk="medium",
            args=_t(
                url=Arg("the address of the page to read"),
                looking_for=Arg(
                    "what you are trying to find out, so the relevant part of the "
                    "page is returned", required=False),
            ),
            run=web_tools.fetch_url,
            confirm=web_tools.needs_permission,
            preview_args=("url", "looking_for"),
            pure=True,
        ),
        Tool(
            name="request_folder_access",
            description=(
                "Ask the user to open a folder outside the workspace. Use whenever "
                "they name a place you cannot reach -- 'look in my Downloads', 'save "
                "it to my Documents' -- rather than asking them whether to use the "
                "workspace instead; they already said where. Opens for reading by "
                "default. Pass also_write='true' when they want something SAVED "
                "there, which also puts that folder under undo."
            ),
            risk="high",
            args=_t(
                path=Arg("the folder the user wants opened, as an absolute path"),
                reason=Arg("why it is needed, in a few words", required=False),
                also_write=Arg(
                    "'true' only if the user explicitly wants files saved there "
                    "too; leave out otherwise", required=False),
            ),
            run=grant_tools.request_folder_access,
            confirm=True,
            preview_args=("path", "reason", "also_write"),
        ),
        Tool(
            name="forget_folder_access",
            description="Close a folder that was opened earlier, so it can no longer be read.",
            risk="low",
            args=_t(path=Arg("the folder to close")),
            run=grant_tools.forget_folder_access,
        ),
        Tool(
            name="resume_work",
            description=(
                "Pick up a piece of work started in another conversation. Use when the "
                "user refers to something they were doing before -- 'continue the "
                "report', 'carry on with the migration'. It brings back what changed, "
                "what was decided and what is still open."
            ),
            risk="low",
            args=_t(name_or_id=Arg("the name of the work to continue")),
            run=task_tools.resume_work,
            pure=True,
        ),
        Tool(
            name="set_goal",
            description=(
                "Record what the current work is for, in the user's own words. Use once, "
                "early, when the user says what they are trying to achieve -- not for "
                "every instruction they give."
            ),
            risk="low",
            args=_t(
                goal=Arg("what the user is trying to achieve, in one sentence"),
                title=Arg("a short name for this work", required=False),
            ),
            run=task_tools.set_goal,
            pure=True,
        ),
        Tool(
            name="note_decision",
            description=(
                "Record something the user has settled that would otherwise be lost when "
                "this conversation ends -- a choice of approach, a naming convention, a "
                "rejected option. Not for things you decided yourself."
            ),
            risk="low",
            args=_t(decision=Arg("what was settled, in one sentence")),
            run=task_tools.note_decision,
            pure=True,
        ),
        Tool(
            name="note_open_question",
            description=(
                "Record something left unresolved, so it is waiting when the work is "
                "picked up again."
            ),
            risk="low",
            args=_t(question=Arg("what is still open, in one sentence")),
            run=task_tools.note_open_question,
            pure=True,
        ),
        Tool(
            name="finish_work",
            description="Mark the current piece of work finished, when the user says it is.",
            risk="low",
            args=_t(),
            run=task_tools.finish_work,
            pure=True,
        ),
        Tool(
            name="schedule_routine",
            description=(
                "Set up work that runs by itself at a set time on set days. Use ONLY "
                "when the user names a time or a rhythm -- 'every morning at 8', "
                "'each weekday', 'daily at 6pm'. For something that should happen when "
                "a file arrives, use watch_folder instead. Never use it to do "
                "something once."
            ),
            risk="medium",
            args=_t(
                at=Arg("the time of day, such as 08:00 or 6pm"),
                days=Arg("which days: 'daily', 'weekdays', 'weekends', or "
                         "names like 'mon,wed,fri'"),
                instruction=Arg("what to do each time, in one clear sentence"),
                name=Arg("a short name for this routine", required=False),
            ),
            run=watch_tools.schedule_routine,
            confirm=True,
            preview_args=("at", "days", "instruction"),
        ),
        Tool(
            name="stop_routine",
            description="Stop and remove a scheduled routine set up earlier.",
            risk="medium",
            args=_t(name_or_id=Arg("the name of the routine to stop")),
            run=watch_tools.stop_routine,
            confirm=True,
        ),
        Tool(
            name="stop_watching",
            description=(
                "Stop and remove a standing rule set up earlier by watch_folder."
            ),
            risk="medium",
            args=_t(name_or_id=Arg("the name of the rule to stop")),
            run=watch_tools.stop_watching,
            confirm=True,
        ),
        Tool(
            name="calculate",
            description=(
                "Evaluate arithmetic or a date delta deterministically. Use for EVERY "
                "number or date calculation. Its expression syntax belongs to this "
                "tool alone and is never valid Python: write 2+2*3, sqrt(144), "
                "2026-08-20 + 30 days, 2026-12-25 - 2026-08-20, or today."
            ),
            risk="low",
            args=_t(expression=Arg("the expression to evaluate")),
            run=calc.calculate,
            pure=True,
        ),
        Tool(
            name="write_file",
            description="Create or overwrite a text/code file in the workspace.",
            risk="medium",
            args=_t(
                path=Arg("workspace-relative path"),
                content=Arg("the complete file contents"),
            ),
            run=fs_tools.write_file,
            confirm=fs_tools.write_file_needs_confirmation,
            preview_args=("path", "content"),
        ),
        Tool(
            name="create_docx",
            description="Generate a Word .docx document. A blank line separates paragraphs.",
            risk="medium",
            args=_t(
                title=Arg("document title"),
                body=Arg("document text"),
                path=Arg("output filename, e.g. report.docx", required=False),
            ),
            run=docs.create_docx,
            preview_args=("path", "title", "body"),
        ),
        Tool(
            name="create_pdf",
            description="Generate a PDF document. A blank line separates paragraphs.",
            risk="medium",
            args=_t(
                title=Arg("document title"),
                body=Arg("document text"),
                path=Arg("output filename, e.g. report.pdf", required=False),
            ),
            run=docs.create_pdf,
            preview_args=("path", "title", "body"),
        ),
        Tool(
            name="run_code",
            description=(
                "Execute a self-contained Python snippet in a sandbox and return its "
                "output. It must print its result. No network, no filesystem outside "
                "its own scratch directory. You must also supply 'checks': Python "
                "assert statements that verify the snippet did what you claim, which "
                "run immediately afterwards in the same namespace."
            ),
            risk="high",
            args=_t(
                code=Arg("the complete Python source to execute"),
                checks=Arg(
                    "assert statements verifying the result, e.g. "
                    "assert total == 55, f'got {total}'"
                ),
            ),
            run=code_exec.run_code,
            # Gated only while the sandbox is unproven -- see code_exec.needs_confirmation.
            confirm=code_exec.needs_confirmation,
            preview_args=("code", "checks"),
        ),
    ]
}

TOOL_NAMES = list(TOOLS)


def available_tools() -> dict:
    """The tools this machine will actually run, right now.

    A tool the user has switched off is not described to the model. Offering
    one and then refusing it wastes a round trip and reads, from the outside,
    like the assistant being broken.
    """
    from .. import settings

    out = dict(TOOLS)
    if settings.web_allowed() == "never":
        for name in ("search_web", "fetch_url"):
            out.pop(name, None)
    return out


def tool_catalogue() -> str:
    lines = []
    for t in available_tools().values():
        arglist = ", ".join(
            f"{n} ({a.description}){'' if a.required else ' [optional]'}"
            for n, a in t.args.items()
        )
        # Deliberately not annotated with whether the tool is gated.
        #
        # It used to say "[ALWAYS needs user confirmation]", and that one phrase
        # was the whole cause of a measured failure: asked to set up a standing
        # rule, the model answered "do you want me to set this up now? I need
        # your confirmation" instead of proposing the call -- in five runs out of
        # six. It had been told the tool needs confirmation, so it asked for it,
        # which makes two questions where the design allows one.
        #
        # Gating is the harness's job and the user's decision. The model's job is
        # to propose the right call; the gate then shows the user the exact
        # arguments and asks once. Telling the model about the gate buys nothing
        # -- it cannot skip it -- and costs a wasted round trip.
        lines.append(f"- {t.name}: {t.description} Arguments: {arglist}.")
    return "\n".join(lines)
