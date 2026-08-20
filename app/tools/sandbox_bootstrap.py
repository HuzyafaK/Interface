"""Runs INSIDE the run_code subprocess, before the user snippet.

Python audit hooks (PEP 578) are the enforcement mechanism. They are installed
process-wide, cannot be removed once set, and fire below the Python API surface —
so `import socket`, `__import__("socket")`, `getattr(builtins, ...)`, and
`ctypes` tricks all trip the same wire. That property is what makes this a real
boundary rather than a naming convention.

What is blocked:
  * all network access (socket creation, connect, DNS)
  * spawning processes (subprocess, os.system, os.exec*)
  * opening any path for write outside the scratch directory
  * reading anything outside the scratch directory and the Python install
  * importing ctypes (the standard audit-hook escape hatch)

This is defence in depth, not a jail. It shares a kernel, a user account, and a
filesystem with the caller; a determined exploit against CPython defeats it. The
confirmation gate remains the primary control — this only shrinks the blast
radius of a snippet that is careless rather than hostile.
"""
import sys

SCRATCH = sys.argv[1]
SNIPPET = sys.argv[2]

_BLOCKED_EVENTS = {
    "socket.__new__", "socket.bind", "socket.connect", "socket.getaddrinfo",
    "socket.gethostbyname", "socket.sendto",
    "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn",
    "os.fork", "os.forkpty",
    "ctypes.dlopen", "ctypes.dlsym", "ctypes.call_function",
    "os.putenv", "os.unsetenv",
}

_WRITE_MODES = ("w", "a", "x", "+")


def _norm(path):
    import os

    try:
        return os.path.realpath(os.fspath(path))
    except Exception:
        return str(path)


def _inside(path, root):
    import os

    path, root = _norm(path), _norm(root)
    return path == root or path.startswith(root + os.sep)


class SandboxViolation(PermissionError):
    pass


def _hook(event, args):
    if event in _BLOCKED_EVENTS:
        raise SandboxViolation(f"blocked by sandbox policy: {event}")

    if event == "open":
        path, mode = args[0], (args[1] or "")
        # `open` also fires for integer file descriptors (subprocess plumbing);
        # those carry no path to judge, so leave them to the event-name rules.
        if path is None or isinstance(path, int):
            return
        if any(m in mode for m in _WRITE_MODES):
            if not _inside(path, SCRATCH):
                raise SandboxViolation(
                    f"blocked by sandbox policy: writing outside the scratch "
                    f"directory ({path})"
                )
        else:
            # Reads: the scratch dir plus whatever the interpreter needs to run.
            if not (
                _inside(path, SCRATCH)
                or _inside(path, sys.prefix)
                or _inside(path, sys.base_prefix)
                or any(_inside(path, p) for p in sys.path if p)
            ):
                raise SandboxViolation(
                    f"blocked by sandbox policy: reading outside the scratch "
                    f"directory ({path})"
                )

    if event == "import" and args[0] in {"ctypes", "_ctypes"}:
        raise SandboxViolation("blocked by sandbox policy: importing ctypes")


def main():
    import io
    import runpy

    # Import what the policy needs before the hook is armed; afterwards, the
    # hook's own imports would recurse through it.
    io, runpy  # noqa: B018  (kept bound for clarity)

    sys.addaudithook(_hook)

    sys.argv = [SNIPPET]
    try:
        runpy.run_path(SNIPPET, run_name="__main__")
    except SandboxViolation as exc:
        print(f"SANDBOX: {exc}", file=sys.stderr)
        raise SystemExit(3)


main()
