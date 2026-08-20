"""Letting the assistant look at a picture.

The model on this machine reports `vision` among its capabilities and had never
been shown an image. Measured before building anything: given a bar chart it
read all four values correctly, and given a screenshot of an error it reported
the port number in the message. That capability was sitting idle on hardware the
user already owns, which makes it the cheapest large improvement available.

Images are expensive in context — far more than their word count suggests — so
they are capped, downscaled, and attached only to the turn that needs them
rather than living in the history forever.
"""
from __future__ import annotations

import base64
import io

from .tools.fs_tools import ToolError, rel, resolve

SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}

# Two images is a comparison; five is a context flood that crowds out the
# conversation and slows every later turn.
MAX_IMAGES = 3

# Vision encoders work on modest resolutions. Sending a 4K screenshot costs
# seconds of prefill and buys nothing the model can use.
MAX_EDGE = 1280


def is_image(path_text: str) -> bool:
    return any(str(path_text).lower().endswith(s) for s in SUFFIXES)


def encode(path_text: str) -> str:
    """A workspace image as base64, downscaled if it is larger than useful."""
    target = resolve(path_text, for_write=False)
    if not target.exists():
        raise ToolError(f"no such image: {rel(target)}")
    if not is_image(target.name):
        raise ToolError(f"{rel(target)} is not an image")

    data = target.read_bytes()
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as image:
            if max(image.size) > MAX_EDGE:
                image.thumbnail((MAX_EDGE, MAX_EDGE))
                buffer = io.BytesIO()
                image.convert("RGB").save(buffer, format="PNG", optimize=True)
                data = buffer.getvalue()
    except ImportError:
        pass  # Pillow absent: send it as-is rather than not at all.
    except Exception:
        pass  # Unreadable by Pillow but maybe fine for the model; let it try.

    return base64.b64encode(data).decode()


def encode_all(paths: list[str]) -> list[str]:
    out = []
    for path in paths[:MAX_IMAGES]:
        try:
            out.append(encode(path))
        except ToolError:
            continue
    return out
