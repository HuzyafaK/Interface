"""run_code: execute a Python snippet under a sandbox policy, and check it.

Layers, outermost first:
  1. The confirmation gate (in the harness) -- a human sees the code first.
  2. A separate process: isolated interpreter, scrubbed environment, own cwd.
  3. Audit-hook policy inside that process (`sandbox_bootstrap`): no network, no
     subprocesses, no filesystem outside its scratch directory.
  4. A wall-clock timeout, and truncated output.
  5. **Executable verification**: assertions the model wrote about its own code,
     run against the code it just wrote.

Layer 5 is the one that makes generated code trustworthy rather than merely
plausible. Everywhere else in this system, "did the model get it right?" is a
hard question. For code it is not: the sandbox can simply run it. So the model is
required to state what its snippet should produce, in executable form, and those
assertions run in the same namespace immediately afterwards.

A failed assertion is not a crash, it is a finding -- it comes back as a tool
error naming the failed check, and the model rewrites with the real failure in
front of it. Self-consistency is weak in general and strong when the check
executes.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from ..config import MAX_TOOL_RESULT_CHARS, RUN_CODE_TIMEOUT_S
from .fs_tools import ToolError

BOOTSTRAP = Path(__file__).resolve().parent / "sandbox_bootstrap.py"


def needs_confirmation(arguments: dict) -> bool:
    """Ask for confirmation only while the isolation is unproven.

    Under the verified policy a snippet cannot reach the network, start a
    process, or touch a single file the user owns — it can compute and print.
    Requiring a signature for that is a toll, not a safeguard.

    The waiver is conditional, never assumed: `sandbox_verify` executes the
    escape attempts on this machine at startup, and if any of them succeeds — or
    if the check has not run at all — every snippet is gated again. Setting
    `ASSISTANT_ALWAYS_CONFIRM_CODE=1` keeps the gate on permanently.
    """
    from . import sandbox_verify

    if os.environ.get("ASSISTANT_ALWAYS_CONFIRM_CODE") == "1":
        return True
    return not sandbox_verify.is_verified()

# A scrubbed environment: no tokens, no proxies, no injected startup files.
_SAFE_ENV_KEYS = ("SYSTEMROOT", "COMSPEC", "PATHEXT", "TEMP", "TMP", "PATH", "LANG")

CHECK_MARKER = "__ASSISTANT_CHECKS__"


def _child_env() -> dict:
    env = {k: os.environ[k] for k in _SAFE_ENV_KEYS if k in os.environ}
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _compose(code: str, checks: str) -> str:
    """The snippet, then its assertions, sharing one namespace.

    The marker line separates the snippet's own output from the verification
    phase, so a check that fails can be reported as a failed check rather than as
    the program crashing.
    """
    if not checks.strip():
        return code
    indented = "\n".join("    " + line for line in checks.splitlines())
    return (
        f"{code}\n\n"
        f"print({CHECK_MARKER!r})\n"
        f"try:\n{indented}\n"
        f"    print('CHECKS_PASSED')\n"
        f"except AssertionError as _e:\n"
        f"    print('CHECK_FAILED:', _e or 'assertion failed')\n"
        f"except Exception as _e:\n"
        f"    print('CHECK_ERROR:', type(_e).__name__, _e)\n"
    )


def run_code(args: dict) -> dict:
    code = args.get("code")
    checks = args.get("checks") or ""
    if not code or not code.strip():
        raise ToolError("run_code requires non-empty 'code'")

    with tempfile.TemporaryDirectory(prefix="assistant_run_") as tmp:
        scratch = str(Path(tmp).resolve())
        script = Path(scratch) / "snippet.py"
        script.write_text(_compose(code, checks), encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-B", str(BOOTSTRAP), scratch, str(script)],
                capture_output=True,
                text=True,
                timeout=RUN_CODE_TIMEOUT_S,
                cwd=scratch,
                env=_child_env(),
                stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired:
            raise ToolError(f"execution exceeded {RUN_CODE_TIMEOUT_S}s and was killed")

        produced = sorted(p.name for p in Path(scratch).iterdir() if p.name != "snippet.py")

    stdout = proc.stdout
    stderr = proc.stderr[:MAX_TOOL_RESULT_CHARS]

    if proc.returncode == 3 and "SANDBOX:" in stderr:
        violation = next((ln for ln in stderr.splitlines() if ln.startswith("SANDBOX:")), stderr)
        raise ToolError(
            f"the snippet was stopped by the sandbox: {violation.removeprefix('SANDBOX: ')}. "
            "It cannot use the network, start processes, or touch files outside its "
            "own scratch directory."
        )

    # Split the snippet's real output from the verification phase.
    program_output, _, check_output = stdout.partition(CHECK_MARKER + "\n")
    if not _:
        program_output, check_output = stdout, ""
    program_output = program_output[:MAX_TOOL_RESULT_CHARS]

    if proc.returncode != 0:
        return {
            "exit_code": proc.returncode,
            "stdout": program_output,
            "stderr": stderr,
            "failed": True,
        }

    if checks.strip():
        if "CHECK_FAILED:" in check_output or "CHECK_ERROR:" in check_output:
            detail = next(
                (ln for ln in check_output.splitlines()
                 if ln.startswith(("CHECK_FAILED:", "CHECK_ERROR:"))),
                "a check failed",
            )
            # A failed check is a real defect in code that otherwise ran fine.
            # Reporting it as an error is what stops it being presented as a
            # working answer.
            raise ToolError(
                f"the code ran, but its own verification failed -- {detail}. "
                f"Output was: {program_output.strip()[:300] or '(nothing printed)'}. "
                "Fix the code so the check passes, or correct the check if it was wrong."
            )
        if "CHECKS_PASSED" not in check_output:
            raise ToolError(
                "the verification block did not complete, so the result is unverified."
            )

    result: dict = {
        "exit_code": 0,
        "stdout": program_output,
        "stderr": stderr,
        "verified": bool(checks.strip()),
    }
    if checks.strip():
        result["checks_passed"] = checks.strip()[:600]
    if produced:
        result["files_created_in_scratch"] = produced
        result["note_files"] = (
            "These files were written to the sandbox scratch directory, which is "
            "deleted when the snippet ends. Use write_file to save anything durable."
        )
    if not program_output.strip():
        result["note"] = (
            "the snippet ran but printed nothing, so it produced no result. "
            "Do not claim it worked. If it only defined functions, resubmit it "
            "with the call and a print() at module level."
        )
    return result
