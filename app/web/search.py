"""Finding pages, without putting a company between the user and the question.

`WEB.md` judged the options and the ranking still holds: a paid API bills the
user and sends every query to a vendor; scraping an engine's HTML is fragile and
against its terms. What is left is a **self-hosted SearxNG**, which is one
container, needs no key, and means nobody outside the machine sees the queries.

That is the target, and it is not something to require before the feature works
at all. So there is a ladder, and the answer says which rung it used — search
quality is most of answer quality, and a user who is being served by the shallow
fallback deserves to know that rather than concluding the assistant is stupid.

1. **SearxNG**, if one is running. Found automatically on the usual ports, or
   named in `ASSISTANT_SEARX_URL`. No key, no third party, full web.
2. **Wikipedia's own API**, keyless and official, for the factual lookups that
   are most of what gets asked. Not a web search, and said not to be.
3. **DuckDuckGo's Instant Answer API**, keyless and official. Shallow by
   design — definitions and disambiguation rather than results.

Nothing here scrapes. If a rung needs a key or breaks a term of service, it is
not on the ladder.
"""
from __future__ import annotations

import json
import os
import socket
from urllib.parse import quote

from . import policy

SEARX_ENV = "ASSISTANT_SEARX_URL"
# Where a self-hosted instance normally answers. Checked once, cheaply, by
# opening a socket rather than by making a request.
SEARX_CANDIDATES = ("http://127.0.0.1:8080", "http://127.0.0.1:8888",
                    "http://127.0.0.1:4000")

MAX_RESULTS = 8
_searx_cache: tuple[float, str | None] = (0.0, None)


def _port_open(host: str, port: int, timeout: float = 0.35) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def searx_endpoint(refresh: bool = False) -> str | None:
    """A SearxNG this machine can reach, if there is one.

    Auto-detected rather than configured, because "install SearxNG then paste
    its URL into a settings screen" is two questions, and the second one has an
    obviously correct answer the app can work out for itself.
    """
    import time as _time

    global _searx_cache
    checked_at, found = _searx_cache
    if not refresh and _time.time() - checked_at < 60:
        return found

    from .. import settings

    configured = (settings.get("searx_url") or "").strip().rstrip("/")
    configured = configured or os.environ.get(SEARX_ENV, "").strip().rstrip("/")
    if configured:
        _searx_cache = (_time.time(), configured)
        return configured

    for base in SEARX_CANDIDATES:
        host, _, port = base.removeprefix("http://").partition(":")
        if _port_open(host, int(port or 80)):
            _searx_cache = (_time.time(), base)
            return base
    _searx_cache = (_time.time(), None)
    return None


def _get_json(url: str, *, allow_local: bool = False) -> dict:
    import httpx

    if not allow_local:
        policy.check_destination(url)
    with httpx.Client(follow_redirects=False, timeout=15,
                      headers={**policy.SAFE_HEADERS, "Accept": "application/json"},
                      trust_env=False) as client:
        response = client.get(url)
    response.raise_for_status()
    return response.json()


def _searx(query: str, base: str) -> list[dict]:
    # A local instance is exactly the destination `policy` forbids, and that is
    # correct for pages the *model* asks for. This one is not model-supplied:
    # it is the user's own search service, found by this code, never named by a
    # web page. The exemption is here and nowhere else.
    url = f"{base}/search?q={quote(query)}&format=json&safesearch=1"
    data = _get_json(url, allow_local=True)
    out = []
    for item in (data.get("results") or [])[:MAX_RESULTS]:
        out.append({
            "title": (item.get("title") or "").strip(),
            "url": (item.get("url") or "").strip(),
            "snippet": (item.get("content") or "").strip()[:400],
        })
    return out


def _wikipedia(query: str) -> list[dict]:
    url = ("https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch="
           f"{quote(query)}&srlimit={MAX_RESULTS}&format=json&origin=*")
    data = _get_json(url)
    out = []
    for item in (data.get("query", {}).get("search") or []):
        title = item.get("title") or ""
        snippet = (item.get("snippet") or "").replace('<span class="searchmatch">', "")
        snippet = snippet.replace("</span>", "")
        out.append({
            "title": title,
            "url": "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_")),
            "snippet": snippet[:400],
        })
    return out


def _duckduckgo(query: str) -> list[dict]:
    url = (f"https://api.duckduckgo.com/?q={quote(query)}&format=json"
           "&no_html=1&skip_disambig=0&t=local-assistant")
    data = _get_json(url)
    out = []
    if data.get("AbstractText"):
        out.append({"title": data.get("Heading") or query,
                    "url": data.get("AbstractURL") or "",
                    "snippet": data["AbstractText"][:400]})
    for topic in (data.get("RelatedTopics") or []):
        entries = topic.get("Topics") or [topic]
        for entry in entries:
            if entry.get("FirstURL") and entry.get("Text"):
                out.append({"title": entry["Text"].split(" - ")[0][:120],
                            "url": entry["FirstURL"],
                            "snippet": entry["Text"][:400]})
        if len(out) >= MAX_RESULTS:
            break
    return out[:MAX_RESULTS]


def search(query: str) -> dict:
    """Results, and an honest note about where they came from."""
    query = (query or "").strip()
    if not query:
        return {"results": [], "source": "none", "note": "no query given"}

    base = searx_endpoint()
    if base:
        try:
            results = _searx(query, base)
            if results:
                return {"results": results, "source": "searxng",
                        "note": f"searched the web through your own SearxNG at {base}"}
        except Exception:
            pass  # fall down the ladder rather than failing the turn

    attempts: list[tuple[str, str]] = []
    for name, fn, note in (
        ("wikipedia", _wikipedia,
         "Wikipedia only — no web search is configured on this machine"),
        ("duckduckgo", _duckduckgo,
         "DuckDuckGo's Instant Answer API, which is shallow — it gives "
         "definitions rather than search results"),
    ):
        try:
            results = fn(query)
        except Exception as exc:
            attempts.append((name, f"{type(exc).__name__}"))
            continue
        if results:
            return {"results": results, "source": name,
                    "note": note + ". Running a local SearxNG would give real "
                                   "web search with no third party involved."}
        attempts.append((name, "no results"))

    return {
        "results": [], "source": "none",
        "note": ("nothing could be searched: " +
                 ", ".join(f"{n} ({why})" for n, why in attempts)),
    }
