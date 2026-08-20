"""The decision grammar handed to Ollama's `format` parameter.

The design rule this file exists to enforce: **an invalid state should not be
representable in the grammar.** Constrained decoding does not merely reject bad
output, it makes bad output unreachable during sampling — so every invariant
pushed down into this schema is an invariant that needs no prompt, no validation,
and no retry.

Measured, on qwen3.5:4b:

* A flat schema with `decision` as a free enum and `sequence` allowed to be empty
  produced `{"decision": "use_tools", "sequence": []}` — a commitment to call a
  tool with no call attached — on 3/3 arithmetic prompts at temperature 0.0.
* The discriminated union below makes that value unrepresentable. Same prompts,
  same model: 8/8 correct calls at both temperature 0.0 and 0.2.

The bug was in the grammar, not the model.
"""
from __future__ import annotations

from .tools.registry import TOOLS


def _call_schema(tool) -> dict:
    """One branch per tool: the name pins the argument shape.

    `needs_earlier_result` exists because of a measured failure mode. Asked to
    "count the files and write the number to count.txt", Phi-4-mini emitted:

        write_file(path="count.txt", content="{'number_of_files': 'NUMBER'}")

    and Qwen, asked to compute 12*12 and save it, emitted the write with
    content="144" *before* `calculate` ran — it did the arithmetic itself, which
    is the one thing harness rule #5 forbids.

    Both are the same bug: a step whose arguments depend on a result nobody has
    observed yet forces the model to invent those arguments. Small models are
    poor at *filling* such a value and much better at *declaring* that it is not
    yet knowable — so the grammar makes them declare it, and the harness stops
    the sequence there and re-plans with the real result in hand.
    """
    return {
        "type": "object",
        "properties": {
            "tool_name": {"const": tool.name},
            "arguments": tool.arg_schema(),
            "needs_earlier_result": {"type": "boolean"},
        },
        "required": ["tool_name", "arguments", "needs_earlier_result"],
    }


def build_decision_schema(tool_names: list[str] | None = None) -> dict:
    """Compile the decision grammar, optionally narrowed to a subset of tools.

    Narrowing matters: a schema offering only the tools relevant to the turn is a
    smaller grammar and a smaller decision space for a 4B model.
    """
    tools = [TOOLS[n] for n in (tool_names or list(TOOLS))]
    return {
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "decision": {"const": "use_tools"},
                    # minItems=1 is the whole point: "I will use tools" and "here
                    # are zero tools" can no longer be said in the same breath.
                    "sequence": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"anyOf": [_call_schema(t) for t in tools]},
                    },
                },
                "required": ["decision", "sequence"],
            },
            {
                "type": "object",
                "properties": {
                    "decision": {"const": "answer"},
                    "direct_answer": {"type": "string"},
                },
                "required": ["decision", "direct_answer"],
            },
            {
                "type": "object",
                "properties": {
                    "decision": {"const": "clarify"},
                    "clarifying_question": {"type": "string"},
                },
                "required": ["decision", "clarifying_question"],
            },
        ]
    }


DECISION_SCHEMA = build_decision_schema()

# The same grammar with "clarify" removed, so clarifying is unrepresentable
# rather than merely discouraged.
#
# Why this exists: asked to set up a standing rule -- a request with nothing
# ambiguous in it -- the model kept replying "do you want me to set this up
# now?", which is asking permission for something the harness already gates with
# the exact arguments on screen. Strengthening the prompt changed nothing. A
# deterministic check on the wording got it from 0/4 to 2/4, and then the model
# simply invented phrasings the check did not cover -- 1/6 on the next
# measurement. That is what chasing a behaviour at the rightmost layer looks
# like.
#
# So on the retry the option is taken away. The model is told once that it does
# not need permission; if it tries to ask anyway, the branch is not in the
# grammar and the sampler cannot reach it. Same move that retired the
# empty-sequence retry.
DECISION_SCHEMA_NO_CLARIFY = {
    "anyOf": [
        branch for branch in DECISION_SCHEMA["anyOf"]
        if branch["properties"]["decision"]["const"] != "clarify"
    ]
}

# The audit asks one named question and answers it in one shape. `verdict` is
# derived from `invented_values` in code, not asked for — a model that lists two
# invented values and then votes "grounded" is a contradiction the grammar
# should not have to arbitrate.
FABRICATION_SCHEMA = {
    "type": "object",
    "properties": {
        "invented_values": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["invented_values"],
}
