"""Finding Ollama, and keeping hold of it.

On the most common local setup on Windows — Ollama running inside WSL, the app
running on the host — the connection is not a constant. Windows' localhost
forwarding into WSL drops and re-establishes on its own; `localhost` resolves to
`::1` first on some Python stacks while Ollama listens on IPv4 only; a user who
started Ollama from a terminal has a different reachable address than one running
it as a service.

Observed on the development machine, over a single minute: `localhost:11434`
answered, then refused every connection, then answered again, with the server
untouched the whole time.

None of that is the user's problem to understand. A local assistant that says
"backend unreachable" and stops is asking its owner to debug WSL networking in
order to ask a question. So the endpoint is discovered rather than configured,
cached while it works, and rediscovered the moment it stops.
"""
from __future__ import annotations

import os
import platform
import subprocess
import time

import httpx

DEFAULT_PORT = 11434
_cache: str | None = None
_last_probe: float = 0.0
PROBE_INTERVAL = 2.0


def _wsl_addresses() -> list[str]:
    """The WSL VM's own address, for setups where forwarding is not in play."""
    if platform.system() != "Windows":
        return []
    try:
        out = subprocess.run(["wsl", "-e", "hostname", "-I"],
                             capture_output=True, text=True, timeout=6)
        raw = out.stdout.replace("\x00", "").strip()
        return [f"http://{ip}:{DEFAULT_PORT}" for ip in raw.split() if ip.count(".") == 3]
    except Exception:
        return []


def candidates() -> list[str]:
    found: list[str] = []
    if configured := os.environ.get("OLLAMA_URL") or os.environ.get("OLLAMA_HOST"):
        url = configured if configured.startswith("http") else f"http://{configured}"
        found.append(url.rstrip("/"))
    # 127.0.0.1 before localhost: it skips the IPv6-first resolution that makes
    # `localhost` fail against an IPv4-only listener.
    found += [f"http://127.0.0.1:{DEFAULT_PORT}", f"http://localhost:{DEFAULT_PORT}"]
    found += _wsl_addresses()
    seen, ordered = set(), []
    for url in found:
        if url not in seen:
            seen.add(url)
            ordered.append(url)
    return ordered


async def _alive(url: str, timeout: float = 2.5) -> bool:
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            return (await client.get(f"{url}/api/tags")).status_code == 200
    except Exception:
        return False


async def resolve(force: bool = False) -> str | None:
    """The current working Ollama base URL, or None if nothing answers."""
    global _cache, _last_probe

    if _cache and not force and (time.time() - _last_probe) < PROBE_INTERVAL:
        return _cache
    if _cache and not force and await _alive(_cache):
        _last_probe = time.time()
        return _cache

    for url in candidates():
        if await _alive(url):
            _cache = url
            _last_probe = time.time()
            return url
    _cache = None
    return None


def current() -> str:
    return _cache or f"http://127.0.0.1:{DEFAULT_PORT}"


def diagnosis() -> str:
    """What to tell the user when nothing answers -- specific, not 'unreachable'."""
    tried = ", ".join(candidates())
    hint = (
        "Ollama does not appear to be running. Start it with `ollama serve`."
        if platform.system() != "Windows"
        else (
            "Ollama is not answering. If it runs inside WSL, Windows' port "
            "forwarding sometimes drops — it usually returns within a few seconds, "
            "or `wsl --shutdown` and reopening WSL restores it."
        )
    )
    return f"{hint} (tried: {tried})"
