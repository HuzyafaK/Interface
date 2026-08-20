"""First run: get the machine ready without asking the user to.

The expectation gap this product exists to close starts before the first
question is typed. A local assistant that opens on *"install Ollama, then pull a
model, then pick which one, then install these six Python packages"* has already
lost the person it was built for — not because any step is hard, but because
every one of them is a decision they cannot make yet.

So the rule here is: **decide it, do it, and say what you are doing.**

That is not the same as doing it silently. Downloading three gigabytes onto
someone's disk is a thing they are entitled to see happen, so this reports
progress the whole way: which file, how far through, how much is left. What it
does not do is stop and ask permission for something with only one sensible
answer.

What gets provisioned, and why each is the default rather than a question:

* **A chat model that supports tools.** Without one the product does not
  function at all; `catalogue.py` already knows which are tested here.
* **An embedding model.** Small next to the chat model, and it is the difference
  between search that matches words and search that matches meaning.
* **The Python packages** that turn "write me a report" into a real `.docx`
  rather than an apology.

Everything is checked before it is fetched, so a second run costs nothing, and
an interrupted one resumes rather than restarting.
"""
from __future__ import annotations

import asyncio
import importlib
import subprocess
import sys

from .runtime import catalogue

# The chat model this ships with. Chosen, not asked: it is the one every
# measurement in this project was taken against, it supports tools, and it fits
# on a 6 GB card. A machine with something better already installed keeps it.
DEFAULT_CHAT_MODEL = "qwen3.5:4b"

# Small, well-tested, and the whole reason search can match meaning.
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"

# What each package actually buys the user, in their terms rather than ours --
# this text is what the setup screen shows while it installs.
OPTIONAL_PACKAGES = {
    "httpx": "reading web pages",
    "lxml": "pulling the article out of a web page",
    "docx": "writing Word documents",
    "reportlab": "writing PDFs",
    "openpyxl": "reading spreadsheets",
    "PIL": "reading screenshots and images",
    "pypdf": "reading PDFs",
}

PIP_NAMES = {"docx": "python-docx", "PIL": "pillow"}

_state: dict = {
    "status": "idle",     # idle | working | ready | failed
    "step": "",
    "detail": "",
    "percent": 0,
    "done": [],
    "problems": [],
}


def state() -> dict:
    return dict(_state)


def missing_packages() -> list[str]:
    out = []
    for module in OPTIONAL_PACKAGES:
        try:
            importlib.import_module(module)
        except Exception:
            out.append(module)
    return out


async def _installed() -> list[dict]:
    from . import ollama_client

    try:
        return await ollama_client.installed_models(refresh=True)
    except Exception:
        return []


async def plan() -> dict:
    """What is missing, without changing anything."""
    from . import vectors

    installed = await _installed()
    names = [m["name"] for m in installed]
    has_chat = any(m.get("supports_tools") for m in installed)
    has_embedding = any(
        any(hint in n.lower() for hint in vectors.EMBEDDING_HINTS) for n in names)
    return {
        "chat_model": None if has_chat else DEFAULT_CHAT_MODEL,
        "embedding_model": None if has_embedding else DEFAULT_EMBEDDING_MODEL,
        "packages": missing_packages(),
        "installed": names,
    }


async def _pull(model: str) -> None:
    """Pull one model, reporting progress as it goes.

    Ollama streams this, so there is no excuse for a spinner: the user gets the
    file, the fraction and the remaining size, which is what turns a three
    gigabyte wait from alarming into ordinary.
    """
    import json

    import httpx

    from .runtime import endpoint

    base = await endpoint.resolve()
    _state.update(step=f"Downloading {model}", detail="starting", percent=0)
    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream("POST", f"{base}/api/pull",
                                 json={"model": model}) as response:
            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("error"):
                    raise RuntimeError(event["error"])
                total, completed = event.get("total"), event.get("completed")
                if total:
                    _state["percent"] = round(100 * (completed or 0) / total)
                    _state["detail"] = (
                        f"{(completed or 0) / 1e9:.1f} of {total / 1e9:.1f} GB")
                elif event.get("status"):
                    _state["detail"] = event["status"]
    _state["done"].append(model)


def _install_packages(missing: list[str]) -> list[str]:
    """Install what is missing into this interpreter, one at a time.

    One at a time on purpose: a single failure in a batch install takes the
    whole batch with it, and every one of these is independently useful. A
    machine that cannot build `lxml` should still get Word documents.
    """
    failed = []
    for module in missing:
        name = PIP_NAMES.get(module, module)
        _state.update(step=f"Installing {name}",
                      detail=f"for {OPTIONAL_PACKAGES[module]}", percent=0)
        try:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--quiet",
                 "--disable-pip-version-check", name],
                check=True, capture_output=True, timeout=600)
            _state["done"].append(name)
        except Exception as exc:
            failed.append(f"{name} ({OPTIONAL_PACKAGES[module]})")
            _state["problems"].append(
                f"could not install {name}, so {OPTIONAL_PACKAGES[module]} is "
                f"unavailable: {str(exc)[:120]}")
    return failed


async def provision() -> dict:
    """Make this machine ready. Safe to run on every start."""
    if _state["status"] == "working":
        return state()
    _state.update(status="working", step="Checking what this machine has",
                  detail="", percent=0, done=[], problems=[])

    try:
        needed = await plan()

        if needed["packages"]:
            await asyncio.to_thread(_install_packages, needed["packages"])

        for model in (needed["chat_model"], needed["embedding_model"]):
            if model:
                try:
                    await _pull(model)
                except Exception as exc:
                    _state["problems"].append(
                        f"could not download {model}: {str(exc)[:160]}")

        # The embedding index is built once, here, rather than on the first
        # search -- the first search is exactly when someone is waiting.
        from . import vectors

        if await vectors.available_model():
            _state.update(step="Indexing your workspace", detail="", percent=0)
            try:
                await vectors.refresh()
            except Exception as exc:
                _state["problems"].append(f"could not index the workspace: {exc}")

        _state.update(status="ready", step="Ready", detail="", percent=100)
    except Exception as exc:
        _state.update(status="failed", step="Setup could not finish",
                      detail=str(exc)[:200])
    return state()
