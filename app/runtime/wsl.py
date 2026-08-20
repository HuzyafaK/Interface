"""Keeping the WSL virtual machine awake, because Ollama lives inside it.

## The diagnosis

On Windows with Ollama installed inside WSL, the assistant was unreliable in a
way that looked like several separate problems: connections refused at random,
streams dropping mid-answer, and models unloading seconds after being loaded with
`keep_alive: 2h`.

They were one problem. Checking the process told the whole story:

    ps -o etimes= -p $(pgrep -f 'ollama serve')   ->   2

Two seconds. Every time. WSL2 shuts its virtual machine down shortly after the
last session detaches, and everything inside it — Ollama, the loaded model, the
open sockets — goes with it. Then the next request wakes WSL, Ollama starts
cold, and the cycle repeats. `keep_alive` was being honoured perfectly; the
process honouring it kept dying.

Confirmed by holding one session open:

    without a held session   ollama uptime 2s,  model gone after 20s idle
    with a held session      ollama uptime 40s, model still resident

## The fix

While the assistant runs, it holds one trivial WSL process open — a `sleep`. That
is enough to stop the VM idling out, which keeps Ollama alive, which is what
makes a preloaded model stay preloaded.

It is a child process: it exits when the app exits, it costs nothing, and it
changes no configuration on the machine. The alternative is asking every user to
edit `.wslconfig` and understand `vmIdleTimeout`, which is exactly the kind of
maintenance this project exists to absorb.

Set `ASSISTANT_NO_WSL_KEEPALIVE=1` to switch it off.
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess

_process: subprocess.Popen | None = None
_state: dict = {"active": False, "reason": "not needed on this platform"}


def _clean(text: str) -> str:
    # `wsl.exe` speaks UTF-16 to a pipe, which arrives full of NULs.
    return text.replace("\x00", "").strip()


def ollama_runs_in_wsl() -> bool:
    """Is the Ollama we are talking to living inside WSL?"""
    if platform.system() != "Windows" or not shutil.which("wsl"):
        return False
    try:
        out = subprocess.run(["wsl", "-e", "bash", "-lc", "pgrep -f 'ollama serve' | head -1"],
                             capture_output=True, text=True, timeout=20)
        return bool(_clean(out.stdout))
    except Exception:
        return False


def ollama_uptime_seconds() -> int | None:
    """How long the Ollama process has been alive. A value that keeps resetting
    to near zero is the signature of the VM cycling underneath it."""
    if platform.system() != "Windows" or not shutil.which("wsl"):
        return None
    try:
        out = subprocess.run(
            ["wsl", "-e", "bash", "-lc",
             "ps -o etimes= -p $(pgrep -f 'ollama serve' | head -1) 2>/dev/null"],
            capture_output=True, text=True, timeout=20)
        value = _clean(out.stdout)
        return int(value) if value.isdigit() else None
    except Exception:
        return None


def start() -> dict:
    """Hold a session open for as long as this app runs."""
    global _process

    if os.environ.get("ASSISTANT_NO_WSL_KEEPALIVE") == "1":
        _state.update(active=False, reason="disabled by ASSISTANT_NO_WSL_KEEPALIVE")
        return _state
    if _process is not None and _process.poll() is None:
        return _state
    if not ollama_runs_in_wsl():
        _state.update(active=False, reason="Ollama is not running inside WSL")
        return _state

    try:
        _process = subprocess.Popen(
            ["wsl", "-e", "sleep", "infinity"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        _state.update(
            active=True,
            reason="holding a WSL session open so Ollama is not shut down with the VM "
                   "— this is what lets a loaded model stay loaded",
        )
    except Exception as exc:
        _process = None
        _state.update(active=False, reason=f"could not hold a WSL session: {exc}")
    return _state


def stop() -> None:
    global _process
    if _process is not None and _process.poll() is None:
        _process.terminate()
        try:
            _process.wait(timeout=5)
        except Exception:
            _process.kill()
    _process = None
    _state.update(active=False, reason="stopped")


def status() -> dict:
    alive = _process is not None and _process.poll() is None
    return {**_state, "holding": alive}
