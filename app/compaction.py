"""Making room without losing the thread.

The window here is small — 16k on this GPU, not 200k — so a working session
reaches the limit quickly, and what happens at that moment decides whether the
assistant feels continuous or amnesiac.

The previous behaviour was truncation: old tool output collapsed to a one-line
receipt. Cheap, deterministic, and it threw away the answer. This replaces it
with summarisation, which keeps the substance — but summarisation is a model
task, and this project does not trust the model with facts. So compaction is
built in two halves:

* **A deterministic ledger**, extracted with regexes: every file path touched,
  every tool used, every number the tools returned. It cannot drift, because
  nothing interprets it.
* **A model-written narrative** of what was being attempted and decided, which is
  the part a summary is actually good at.

The ledger is appended to the narrative verbatim. If the summary forgets that
`report.md` was the file under discussion, the ledger still says so.

Two rules that are not negotiable:

1. **Recent turns are never compacted.** The live exchange stays verbatim.
2. **Compaction is announced.** Silently forgetting is how an assistant loses
   someone's trust; a visible note is how it keeps it.
"""
from __future__ import annotations

import re

from . import ollama_client

# Fold when the prompt reaches this share of the usable window. Not higher: the
# summarising call needs room to run, and the turn after it needs room to answer.
COMPACT_AT = 0.72

# How much of the tail stays verbatim, in messages. The live exchange is the part
# a summary would damage most.
KEEP_RECENT = 8

SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {"summary": {"type": "string"}},
    "required": ["summary"],
}

SUMMARY_PROMPT = """You are compressing the earlier part of a working session so it can continue.

Write a compact account of what happened: what the user was trying to do, what was
found, what was decided, and anything still unfinished. Be specific about names and
intentions. Do not editorialise, do not add anything that is not in the transcript,
and do not write a preamble — just the account.

Facts such as file paths and numbers are preserved separately and automatically, so
concentrate on intent, decisions and open threads."""

# Real file extensions only. Matching any short suffix filled the ledger with
# `np.ones`, `X.shape` and `w.shape` under the heading "files involved" — a
# summary that lists library calls as files is worse than no summary, because it
# is confidently wrong about what the session was working on.
_PATHS = re.compile(
    r"\b[\w./\\:-]+\.(?:txt|md|markdown|rst|log|csv|tsv|json|ya?ml|toml|ini|cfg"
    r"|py|js|mjs|ts|tsx|jsx|html?|css|scss|sql|sh|bat|ps1|java|c|h|cpp|hpp|cs|go"
    r"|rs|rb|php|swift|kt|xml|svg|tex|pdf|docx?|xlsx?|pptx?|png|jpe?g|gif|webp"
    r"|zip|tar|gz)\b",
    re.I,
)
_TOOLS = re.compile(r"\[tool_result:(\w+)\]")
_RESULTS = re.compile(r'"result":\s*("?[-\w.:]+"?)')
# Figures a tool showed us that were not its "result" -- a budget line inside a
# file, a count inside a listing. Losing one of these is losing the answer, so
# they are captured too. Three digits or more: shorter numbers are usually
# structure (line numbers, indexes) rather than facts.
_FIGURES = re.compile(r"(?<![\w.])\d{3,}(?:\.\d+)?(?![\w.])")
# Byte counts and offsets the harness itself adds; not the user's figures.
_NOISE_KEYS = re.compile(r'"(?:bytes|bytes_written|size|line|count|files_scanned)":\s*\d+')


def ledger(messages: list[dict]) -> str:
    """The part of the history that must survive verbatim, extracted, not written.

    Deterministic on purpose: a summary that forgets a filename is a summary that
    sends the next turn to the wrong file.
    """
    paths, tools, results = [], [], []
    for message in messages:
        content = message.get("content") or ""
        for match in _PATHS.findall(content):
            if match not in paths and not match.startswith("2026-"):
                paths.append(match)
        for match in _TOOLS.findall(content):
            if match not in tools:
                tools.append(match)
        for match in _RESULTS.findall(content):
            value = match.strip('"')
            if value not in results:
                results.append(value)
        if content.startswith("[tool_result:"):
            # Strip the harness's own bookkeeping first, so a file's figures are
            # not buried under byte counts.
            body = _NOISE_KEYS.sub("", content)
            for figure in _FIGURES.findall(body):
                if figure not in results:
                    results.append(figure)

    parts = []
    if paths:
        parts.append("files involved: " + ", ".join(paths[:20]))
    if tools:
        parts.append("tools used: " + ", ".join(tools[:12]))
    if results:
        parts.append("values computed: " + ", ".join(results[:12]))
    return "; ".join(parts)


def split(messages: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """(system, foldable, recent) — the system prompt is never folded."""
    system = messages[:1] if messages and messages[0].get("role") == "system" else []
    body = messages[len(system):]
    if len(body) <= KEEP_RECENT:
        return system, [], body
    return system, body[:-KEEP_RECENT], body[-KEEP_RECENT:]


def should_compact(prompt_tokens: int, context: int) -> bool:
    return context > 0 and prompt_tokens >= int(context * COMPACT_AT)


async def compact_messages(model: str, messages: list[dict], context: int) -> dict | None:
    """Fold the older half of a conversation into one message. Returns a report."""
    system, foldable, recent = split(messages)
    if len(foldable) < 4:
        return None  # nothing worth the round trip

    transcript = "\n".join(
        f"{m['role']}: {(m.get('content') or '')[:1200]}" for m in foldable
    )
    facts = ledger(foldable)

    try:
        result, _ = await ollama_client.chat_json(
            model,
            [{"role": "system", "content": SUMMARY_PROMPT},
             {"role": "user", "content": transcript[-12000:]}],
            SUMMARY_SCHEMA,
            think=False,
            temperature=0.0,
            context=context,
        )
        narrative = (result.get("summary") or "").strip()
    except ollama_client.OllamaError:
        # Even with no model available, folding to the ledger alone beats
        # carrying the raw history into a window that cannot hold it.
        narrative = ""

    body = narrative or "(earlier turns were compacted; details below)"
    if facts:
        body += f"\n\nRecorded from those turns — {facts}"

    digest = {
        "role": "user",
        "content": f"[earlier in this session, compacted]\n{body}",
    }
    before = sum(len(m.get("content") or "") for m in messages)
    new_messages = system + [digest] + recent
    after = sum(len(m.get("content") or "") for m in new_messages)

    return {
        "messages": new_messages,
        "folded": len(foldable),
        "chars_before": before,
        "chars_after": after,
        "summarised": bool(narrative),
        "ledger": facts,
    }
