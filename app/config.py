"""Runtime configuration for the local assistant harness."""
from __future__ import annotations

import os
from pathlib import Path

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

MODELS = {
    "qwen3.5:4b": {
        "label": "Qwen3.5-4B",
        "supports_thinking": True,
    },
    "phi4-mini:latest": {
        "label": "Phi-4-mini",
        "supports_thinking": False,
    },
}

# Finding #9 / spec: Qwen is the default (better judgment on ambiguous cases).
DEFAULT_MODEL = os.environ.get("ASSISTANT_MODEL", "qwen3.5:4b")

# Thinking is off by default (validated finding #4). When on, cap the budget.
DEFAULT_THINK = False
DEFAULT_THINK_TOKEN_CAP = 300

# Every filesystem tool is confined to this root. Nothing above it is reachable.
WORKSPACE = Path(
    os.environ.get("ASSISTANT_WORKSPACE", Path.home() / "AssistantWorkspace")
).resolve()
WORKSPACE.mkdir(parents=True, exist_ok=True)

# Durable state (sessions, traces, learned approvals) lives beside the workspace.
STATE_DIR = Path(
    os.environ.get("ASSISTANT_STATE_DIR", WORKSPACE.parent / ".assistant-state")
).resolve()
STATE_DIR.mkdir(parents=True, exist_ok=True)

# Context budget: a 4B model degrades long before its window is full, so old tool
# results are evicted to handles rather than carried forever. Measured in chars.
CONTEXT_CHAR_BUDGET = int(os.environ.get("ASSISTANT_CONTEXT_BUDGET", "24000"))

RUN_CODE_TIMEOUT_S = int(os.environ.get("ASSISTANT_RUN_CODE_TIMEOUT", "15"))
MAX_TOOL_RESULT_CHARS = 8000
MAX_TOOL_STEPS = 6  # per user turn, guards against tool loops

# Targeted fabrication check (findings #2 and #6): named-risk, not generic reflection.
FABRICATION_CHECK = os.environ.get("ASSISTANT_FABRICATION_CHECK", "1") == "1"

HOST = os.environ.get("ASSISTANT_HOST", "127.0.0.1")
PORT = int(os.environ.get("ASSISTANT_PORT", "8756"))
