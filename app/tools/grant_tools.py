"""Asking for a folder, which is the user's decision and nobody else's."""
from __future__ import annotations

from .. import grants
from .fs_tools import ToolError


def request_folder_access(args: dict) -> dict:
    try:
        record = grants.grant(
            args.get("path") or "", args.get("reason") or "",
            writable=str(args.get("also_write") or "").strip().lower()
            in ("true", "yes", "1"))
    except grants.GrantError as exc:
        raise ToolError(str(exc))
    # The grant hands back the folder's contents rather than telling the model
    # to go and ask for them.
    #
    # Two measured failures, in order. First, the grant succeeded and the model
    # called `list_directory` on "." -- the workspace -- then reported the
    # workspace's largest file as the answer about Downloads. Confidently wrong,
    # and uncatchable downstream, because every number in it was real; it had
    # simply asked the wrong folder. Naming the exact path in a `next_step`
    # fixed the choice and exposed the next problem: retyping the path turned
    # a "mu" inside the path into the Greek letter mu, so the call failed
    # and it fell back to "." again.
    # Three runs out of three.
    #
    # A path is not something a language model should be asked to copy. The user
    # has just confirmed this exact folder, so handing back what is in it is
    # both what they asked for and one fewer thing to get wrong.
    from .fs_tools import list_directory

    listing = list_directory({"path": record["path"]})
    return {
        "path": record["path"],
        "mode": record["mode"],
        "note": (
            f"{record['path']} can now be read, and its contents are below."
            + (" It can also be written to, and those changes are journalled so "
               "they can be undone." if record["mode"] == "write"
               else " It cannot be written to.")),
        **{k: v for k, v in listing.items() if k != "path"},
    }


def forget_folder_access(args: dict) -> dict:
    target = args.get("path") or ""
    if not grants.revoke(target):
        known = ", ".join(g["path"] for g in grants.granted()) or "none"
        raise ToolError(f"{target!r} was not open. Currently open: {known}")
    return {"closed": target}
