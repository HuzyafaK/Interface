"""The two web tools, and the moment the user is asked.

Being online is a property of *this conversation*, decided once, in the thread,
at the moment something actually needs it — not a preferences toggle, which is a
question asked in the abstract where nobody can answer it, and not a prompt on
every fetch, which is fatigue that gets clicked through.

So the first fetch in a conversation is gated like any other risky action, with
the address and the reason in front of the user. Allow it and this conversation
is online; every other conversation stays offline, and every fetch after that is
visible in the thread as a card.
"""
from __future__ import annotations

from .. import collab, harness_state
from ..web import fetch as web_fetch
from ..web import policy, rank, search as web_search
from .fs_tools import ToolError


def _session():
    session = harness_state.current(collab.current_session.get())
    if session is None:
        raise ToolError("no conversation is open")
    return session


def _private_texts(session) -> list[str]:
    """Everything this conversation has read off disk.

    Passed to the egress check so that a URL carrying any of it is refused. It
    is gathered from the tool results themselves rather than from the model's
    account of what it read, for the usual reason.
    """
    out = []
    for message in session.messages:
        content = message.get("content") or ""
        if content.startswith("[tool_result:read_file") or \
                content.startswith("[tool_result:query_data") or \
                content.startswith("[tool_result:search_content"):
            out.append(content)
    return out


def _went_online(session, url: str) -> None:
    session.online = True
    session.tainted = True
    if url not in session.fetched:
        session.fetched.append(url)


def fetch_url(args: dict) -> dict:
    if offline():
        raise ToolError("the web is switched off in settings")
    session = _session()
    url = (args.get("url") or "").strip()
    try:
        result = web_fetch.fetch(url, _private_texts(session))
    except policy.Refused as exc:
        raise ToolError(str(exc))
    except web_fetch.FetchError as exc:
        raise ToolError(str(exc))

    _went_online(session, result["url"])

    question = (args.get("looking_for") or "").strip()
    passages = rank.best_passages(result["text"], question or result["title"])
    return {
        "url": result["url"],
        "title": result["title"],
        "path": result["path"],
        "cached": result.get("cached", False),
        # The envelope is what the model reads. The whole page is on disk, and
        # named here, so nothing is hidden -- only kept out of a 16k window.
        "content": rank.envelope(result["url"], result["title"], passages,
                                 result["path"]),
        "passages": len(passages),
    }


def needs_permission(args: dict) -> bool:
    """Gated until this conversation has been allowed online, then not again."""
    from .. import settings

    if settings.web_allowed() == "always":
        return False
    try:
        session = _session()
    except ToolError:
        return True
    return not getattr(session, "online", False)


def offline() -> bool:
    """Whether the user has switched the web off entirely."""
    from .. import settings

    return settings.web_allowed() == "never"


def search_web(args: dict) -> dict:
    if offline():
        raise ToolError("the web is switched off in settings")
    session = _session()
    query = (args.get("query") or "").strip()
    if not query:
        raise ToolError("say what to search for")

    # A search query is written by the model and goes out over the wire, so it
    # gets the same check a URL does. "Search for the contents of my notes" is
    # exfiltration with a friendlier name.
    try:
        policy.check_no_private_data("https://search/?q=" + query, _private_texts(session))
    except policy.Refused:
        raise ToolError(
            "that search would send content from your own files out over the "
            "internet, so it was not run. Search for the question, not for the "
            "contents of the file."
        )

    found = web_search.search(query)
    _went_online(session, f"search: {query}")
    if not found["results"]:
        return {"query": query, "source": found["source"], "results": [],
                "note": found["note"]}
    return {
        "query": query,
        "source": found["source"],
        "note": found["note"],
        "results": found["results"],
        "next_step": "Call fetch_url on whichever result actually answers the "
                     "question; these snippets are not enough to answer from.",
    }
