"""Preferences, and the line between a preference and a measurement.

This project has held one rule hard: *every control is a question, and every
question is a tax on someone who did not want to be asked.* That rule is why
there is no model picker, no context slider and no thinking toggle — those are
measurements, and asking a person to guess at them is asking them to do worse
than the machine can.

Two things got conflated under that rule, and the second one was a mistake.

* A control that asks you to decide something the machine can work out **is** a
  tax. Still true. None of those appear below.
* A control that shows you what already exists and lets you change it is **not a
  question at all**. It is a readout with a handle on it. Refusing to build
  those did not reduce the number of questions; it made the system opaque, hid
  most of what it can do, and forced every action — pause that watcher, close
  that folder, forget that fact — through a 4B model that might mis-execute it.

So: **controls for state, settings only for what no measurement can decide.**
Everything here is in the second category, and each one carries the reason it
could not be worked out instead of asked.

What deliberately remains unsettable, and why:

| Not a setting | Because |
|---|---|
| Which model answers | Measured per request against this machine's speed |
| Context window | Measured; the largest that stays on the GPU |
| Thinking on/off | Measured to hurt more than it helps on these models |
| Whether code is sandboxed | Not a preference. It is verified at startup |
| Whether changes are journalled | Not a preference. Undo depends on it |
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from . import store


@dataclass(frozen=True)
class Setting:
    key: str
    default: object
    label: str
    help: str
    kind: str = "text"          # text | choice | toggle | longtext
    choices: tuple = ()
    section: str = "general"


SETTINGS: dict[str, Setting] = {
    s.key: s
    for s in [
        # ---- personalisation: things only the user knows -------------------
        Setting(
            key="display_name", default="", section="you",
            label="What to call you",
            help="Used when it addresses you. Left empty, it does not use a name.",
        ),
        Setting(
            key="about_you", default="", section="you", kind="longtext",
            label="What it should know about you",
            help="Your work, your tools, anything it should assume rather than "
                 "ask. This is added to every conversation.",
        ),
        Setting(
            key="style", default="", section="you", kind="longtext",
            label="How you want it to answer",
            help="Tone and shape. 'Be brief.' 'British English.' 'Show me the "
                 "code before explaining it.' Also added to every conversation.",
        ),
        # ---- appearance: a preference by definition ------------------------
        Setting(
            key="theme", default="system", section="appearance", kind="choice",
            choices=("system", "light", "dark"),
            label="Appearance",
            help="Follows your system by default.",
        ),
        Setting(
            key="density", default="comfortable", section="appearance",
            kind="choice", choices=("comfortable", "compact"),
            label="Density",
            help="Compact fits more on screen and is harder to read. Both are "
                 "reasonable; neither is measurable.",
        ),
        # ---- reach: what it may do without asking again --------------------
        Setting(
            key="web_default", default="ask", section="reach", kind="choice",
            choices=("ask", "always", "never"),
            label="Going online",
            help="Asked once per conversation by default. 'Never' removes the "
                 "web tools entirely. 'Always' skips the question — everything "
                 "a page touches is still gated.",
        ),
        Setting(
            key="searx_url", default="", section="reach",
            label="Your own search server",
            help="A SearxNG address, if you run one. Found automatically on the "
                 "usual ports; this is for anywhere else.",
        ),
        # ---- background work ------------------------------------------------
        Setting(
            key="background_enabled", default=True, section="background",
            kind="toggle",
            label="Let standing rules run",
            help="Watchers and routines act on their own. Switching this off "
                 "stops all of them without deleting any.",
        ),
    ]
}

_CACHE: dict | None = None


def all_settings() -> dict:
    """Every setting, with the user's value or the default."""
    global _CACHE
    if _CACHE is None:
        stored = store.load_settings()
        _CACHE = {k: stored.get(k, s.default) for k, s in SETTINGS.items()}
    return dict(_CACHE)


def get(key: str):
    return all_settings().get(key, SETTINGS[key].default if key in SETTINGS else None)


def update(values: dict) -> dict:
    """Save what was given, ignoring anything that is not a setting.

    Unknown keys are dropped rather than stored: a settings table that accepts
    anything becomes a second, undocumented configuration surface.
    """
    global _CACHE
    clean = {}
    for key, value in (values or {}).items():
        spec = SETTINGS.get(key)
        if spec is None:
            continue
        if spec.kind == "toggle":
            value = bool(value)
        elif spec.kind == "choice":
            if value not in spec.choices:
                continue
        else:
            value = str(value or "")[:2000]
        clean[key] = value
    store.save_settings(clean)
    _CACHE = None
    return all_settings()


def describe() -> str:
    """The personalisation part, injected into every system prompt.

    Only what the user actually filled in. An empty field must cost nothing --
    a prompt that says "the user has not told you their name" is worse than
    silence, and there are three of these.
    """
    values = all_settings()
    lines = []
    if values.get("display_name"):
        lines.append(f"The user's name is {values['display_name']}. Use it sparingly.")
    if values.get("about_you"):
        lines.append(f"About the user, in their words: {values['about_you']}")
    if values.get("style"):
        lines.append(f"How they want you to answer, in their words: {values['style']}")
    if not lines:
        return ""
    return "\n" + "\n".join(lines) + "\n"


def web_allowed() -> str:
    return str(get("web_default") or "ask")


def background_allowed() -> bool:
    return bool(get("background_enabled"))
