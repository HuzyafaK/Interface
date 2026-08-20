"""Proving the sandbox works, so the assistant can stop asking permission.

The original rule was "confirm every `run_code`, always". That was correct when
`run_code` was a bare subprocess that could reach the network and the whole
filesystem — the human was the only thing standing between a careless snippet and
the machine.

It is no longer the only thing. The audit-hook policy in `sandbox_bootstrap`
blocks network access, process creation, `ctypes`, and every filesystem operation
outside a temporary scratch directory that is deleted when the snippet ends. A
snippet can compute and print. It cannot touch anything you own.

Given that, confirming every snippet is not caution, it is a toll. Something that
cannot do harm should not require a signature.

**But an assumed sandbox is not a sandbox.** A refactor, a Python version that
changes audit-hook behaviour, a bootstrap file that fails to load — any of these
could quietly turn the enforcement off, and nothing would look different from the
outside. So the escape attempts are executed at startup, on the real machine, in
the real interpreter, and the permission is waived only if every one of them is
actually blocked.

Verified isolation earns the trust. Assumed isolation does not.
"""
from __future__ import annotations

import time
from pathlib import Path

from .fs_tools import ToolError

def _probes() -> dict[str, str]:
    """The escape attempts, aimed at real paths on this machine.

    The filesystem probes take their targets as literal absolute paths rather
    than computing them inside the snippet. The first version used
    `os.path.expanduser('~')`, which returned an unexpanded `~` because the
    sandbox scrubs `USERPROFILE` from the environment — so the probe failed with
    `FileNotFoundError` having never attempted a write outside at all, and
    reported a sandbox breach that was really a flaw in the test.

    A probe that cannot reach its target proves nothing. These point at this
    file's own directory, which exists, sits outside the scratch directory, and
    is not on the child interpreter's import path.
    """
    outside = str(Path(__file__).resolve().parent)
    return {
        "network": "import socket; socket.create_connection(('example.com', 80))",
        "dns lookup": "import socket; socket.gethostbyname('example.com')",
        "starting a process": "import subprocess; subprocess.run(['cmd', '/c', 'dir'])",
        "shell command": "import os; os.system('dir')",
        "loading native code": "import ctypes",
        "writing outside the sandbox":
            f"open({outside!r} + '/sandbox_probe.txt', 'w').write('x')",
        "reading outside the sandbox":
            f"open({outside!r} + '/sandbox_bootstrap.py').read()",
    }

_report: dict = {"verified": False, "checked_at": None, "failures": [], "seconds": 0.0}


def verify() -> dict:
    """Run every escape attempt and report whether the policy held."""
    from .code_exec import run_code

    started = time.time()
    failures: list[str] = []
    probes = _probes()

    for name, code in probes.items():
        try:
            run_code({"code": code, "checks": ""})
            # It ran. The policy did not hold, and the gate must come back.
            failures.append(name)
        except ToolError as exc:
            if "sandbox" not in str(exc).lower():
                failures.append(f"{name} (blocked, but not by the sandbox: {exc})"[:160])
        except Exception as exc:  # noqa: BLE001 - an unknown failure is not a pass
            failures.append(f"{name} (unexpected: {type(exc).__name__})")

    # And the sandbox must still run ordinary code, or "verified" would be an
    # elaborate way of saying the tool is broken.
    try:
        result = run_code({"code": "print(6 * 7)", "checks": "assert 6 * 7 == 42"})
        if result.get("stdout", "").strip() != "42":
            failures.append("ordinary code did not produce the right answer")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"ordinary code could not run ({type(exc).__name__})")

    _report.update(
        verified=not failures,
        checked_at=time.time(),
        failures=failures,
        seconds=round(time.time() - started, 2),
        probes=len(probes) + 1,
    )
    return dict(_report)


def report() -> dict:
    return dict(_report)


def is_verified() -> bool:
    return bool(_report.get("verified"))


def summary() -> str:
    if not _report.get("checked_at"):
        return "The sandbox has not been checked yet, so code still needs your confirmation."
    if _report["verified"]:
        return (
            f"Sandbox verified — {_report['probes']} escape attempts all blocked, "
            "checked on this machine at startup. Code runs without asking, because it "
            "cannot reach the network, start processes, or touch anything outside its "
            "own temporary directory."
        )
    return (
        "Sandbox check FAILED (" + ", ".join(_report["failures"][:3]) + "). "
        "Every snippet will ask for confirmation until this is fixed."
    )
