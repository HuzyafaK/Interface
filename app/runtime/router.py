"""Decides, per turn, what the toggles used to ask the user.

The product argument for this file: **a control is a question, and every
question is a small tax on someone who did not want to be asked.** A model
picker asks "which of these do you understand better than I do?" A context
slider asks "how much memory should this use?" — a question whose correct answer
requires knowing the KV-cache footprint of a quantised transformer on your
specific card. Shipping those controls is not flexibility, it is an unpaid
support burden handed to the user.

So there are no controls. There is a decision, made from measurements, with a
reason attached — because confidence without legibility is just opacity. The
interface shows what was chosen and why; it does not offer the choice.

Every rule here is deterministic. Routing that calls a model to decide which
model to call is slower, less predictable, and fails in the same ways as the
thing it is routing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import catalogue, profile as profile_mod, residency

# Roughly 3.6 characters per token for English prose mixed with JSON. Used only
# to pick a context rung, where being within ~15% is entirely sufficient.
CHARS_PER_TOKEN = 3.6

# Room for the model's own reply plus a tool result or two on top of the prompt.
RESERVE_TOKENS = 1536

# Measured on the development machine, and the reason this file no longer varies
# the context window per turn:
#
#   changing num_ctx on the same model   -> full reload, 4.8-7.1s
#   switching to the other model         -> full reload, 5.0-5.8s
#   every context rung that fits the GPU -> the same 55-58 tok/s
#
# So a smaller window buys nothing on speed, and changing windows costs seconds.
# An "adaptive" window that oscillates between turns is strictly worse than one
# that is chosen once. The ladder still matters -- it is how the ceiling is
# found -- but it is used to pick one window, not a different one each turn.
#
# The same arithmetic kills speed-based model switching. Phi is 35 tok/s faster,
# which is 0.0065s saved per token; a 5s reload needs ~770 tokens of answer to
# pay for itself, and almost no answer is that long. So a swap has to be worth it
# for a reason speed cannot provide -- and "this model asks instead of guessing"
# is exactly such a reason.
SWAP_COST_SECONDS = 5.0


@dataclass(frozen=True)
class Decision:
    model_id: str
    context: int
    think: bool
    think_budget: int
    reasons: list[str]
    # True when this model is not resident and the user is about to wait for a
    # load. Silence during a 20s load reads as a hang; an explanation reads as
    # a system that knows what it is doing.
    requires_load: bool = False

    def summary(self) -> str:
        """What the status chip shows: the decision, in six words."""
        bits = [catalogue.label_for(self.model_id), f"{self.context // 1024}k context"]
        if self.think:
            bits.append("thinking")
        return " · ".join(bits)


# --------------------------------------------------------------- classification

# An under-specified request: a pronoun or a definite article standing in for
# something never named. These are where a model that guesses does damage.
_AMBIGUOUS = re.compile(
    # An imperative aimed at an unnamed target: "fix the bug", "send it".
    r"^\s*(fix|change|update|send|delete|remove|move|rename|clean|finish|continue)\s+"
    r"(the|it|that|this|them|those)\b"
    # A definite noun phrase with nothing identifying it: "the file", "the error".
    r"|\bthe (file|bug|error|issue|document|script|thing|one|problem)\b"
    r"(?!\s+(called|named|at|in|is|was|that|which|from|for)\b)"
    # A dangling object pronoun at the end of a sentence: "run it", "check them".
    r"|\b(run|check|open|read|show|use|try) (it|them|that one)\b\s*[.?!]?\s*$",
    re.I,
)

# An explicit instruction to the assistant is never "under-specified" -- it is
# fully specified, it just happens to contain a demonstrative.
_DIRECTIVE = re.compile(
    r"\b(remember|note|keep in mind|don'?t forget|from now on|for future reference)\b",
    re.I,
)

# If the message names its target anywhere -- a filename, a quoted string, an
# explicit "called X" -- then a pronoun later in the sentence is a back-reference,
# not a gap. "The file is called report.csv, please read it" is fully specified.
_IDENTIFIED = re.compile(
    r"\b[\w-]+\.[A-Za-z]{1,5}\b"          # report.csv, plan.md
    r"|\b(called|named)\s+\S+"            # ... called plan.md
    r"|[\"'`][^\"'`]{2,}[\"'`]",          # "the thing I mean"
    re.I,
)

# Work that benefits from deliberation rather than recall.
_HARD = re.compile(
    r"\b(why|debug|explain how|design|architect|refactor|trade-?off|compare|"
    r"strategy|root cause|analyse|analyze|prove|derive)\b"
    # "plan" only as the verb or a noun phrase -- never as part of "plan.md".
    r"|\bplan (for|out|through|a|the)\b|\ba plan\b",
    re.I,
)

# Asking where something is written. Measured: Phi answers these with a question
# instead of a search, every time, which costs the user a whole round trip.
_RECALL = re.compile(
    r"\b(where did i|which file|what file|find the file|where is|where are|"
    r"do i have (a|any)|did i write|search for)\b",
    re.I,
)

_TRIVIAL = re.compile(
    r"^\s*(hi|hey|hello|thanks|thank you|ok|okay|yes|no|yep|nope|cool|nice|got it)\b[\s!.?]*$",
    re.I,
)


def classify(text: str) -> set[str]:
    tags = set()
    if _TRIVIAL.match(text or ""):
        tags.add("trivial")
    if (
        _AMBIGUOUS.search(text or "")
        and not _DIRECTIVE.search(text or "")
        and not _IDENTIFIED.search(text or "")
    ):
        tags.add("ambiguous")
    if _RECALL.search(text or ""):
        tags.add("recall")
    if _HARD.search(text or ""):
        tags.add("hard")
    if len(text or "") > 1200:
        tags.add("long")
    return tags


def estimate_tokens(messages: list[dict]) -> int:
    return int(sum(len(m.get("content") or "") for m in messages) / CHARS_PER_TOKEN)


# --------------------------------------------------------------------- routing

def swap_pays_for_itself(current, candidate, expected_tokens: int = 300) -> bool:
    """Would switching models actually finish sooner, reload included?"""
    if current is None or candidate is None or current.peak_tokens_per_second <= 0:
        return True
    if candidate.peak_tokens_per_second <= current.peak_tokens_per_second:
        return False
    saved = expected_tokens * (
        1 / current.peak_tokens_per_second - 1 / candidate.peak_tokens_per_second
    )
    return saved > SWAP_COST_SECONDS


def choose(
    user_text: str,
    messages: list[dict],
    profiles: dict[str, profile_mod.RuntimeProfile],
    preferred: str | None = None,
    loaded: str | None = None,
) -> Decision:
    """Pick the model, the context window and the thinking budget for this turn."""
    usable = {
        mid: p for mid, p in profiles.items()
        if p.supports_tools and p.peak_tokens_per_second > 0
    }
    if not usable:
        # Nothing calibrated yet: use whatever we were given and stay conservative.
        fallback = preferred or (next(iter(profiles), None)) or "qwen3.5:4b"
        p = profiles.get(fallback)
        return Decision(fallback, p.default_context if p else 4096, False, 0,
                        ["not calibrated yet — using conservative defaults"])

    tags = classify(user_text or "")
    reasons: list[str] = []

    # --- which model -------------------------------------------------------
    # A pinned model is honoured; the router explains itself but does not argue.
    if preferred and preferred in usable:
        model_id = preferred
        reasons.append(f"{catalogue.label_for(model_id)} is pinned for this conversation")
    elif "ambiguous" in tags:
        # An under-specified request must go to a model that will ask rather than
        # guess. Measured per model by the capability probe, not assumed.
        askers = {m: p for m, p in usable.items()
                  if catalogue.quirks_for(m).asks_for_clarification}
        pool = askers or usable
        model_id = max(pool, key=lambda m: pool[m].peak_tokens_per_second)
        reasons.append("request is under-specified — routed to a model that asks "
                       "instead of guessing")
    elif "recall" in tags:
        # A specific "where did I write X" must be searched, not queried back at
        # the user. Measured per model by the probe, not assumed.
        doers = {m: p for m, p in usable.items()
                 if catalogue.quirks_for(m).acts_on_specific_requests}
        pool = doers or usable
        model_id = max(pool, key=lambda m: pool[m].peak_tokens_per_second)
        reasons.append("a search request — routed to a model that searches rather "
                       "than asking what you meant")
    elif "hard" in tags and loaded in usable:
        # "Open-ended" is not a measured capability gap, and swapping for it costs
        # a real reload. The probe measured exactly one correctness difference
        # between these models -- whether they ask instead of guessing -- so that
        # is the only gap allowed to move work off a resident model. A hard
        # question gets deliberation on whatever is already here.
        model_id = loaded
        reasons.append(
            f"open-ended question — thinking on {catalogue.label_for(model_id)}, "
            "which is already loaded; swapping would cost a reload for no measured gain"
        )
    elif "hard" in tags:
        model_id = max(usable, key=lambda m: usable[m].max_context)
        reasons.append("open-ended question — routed to the model with the most headroom")
    else:
        # Mechanical work. The fastest model is only the right answer if it is
        # already resident: otherwise the reload costs more than it saves.
        fastest = max(usable, key=lambda m: usable[m].peak_tokens_per_second)
        if loaded not in usable:
            # Nothing resident: this turn pays a load either way, so it should
            # load the model worth keeping rather than the merely quickest.
            model_id = residency.choose_primary(usable) or fastest
            reasons.append(
                f"nothing is loaded yet — starting {catalogue.label_for(model_id)}, "
                "which stays resident for the rest of the session"
            )
            chosen = usable[model_id]
            context = chosen.max_context
            reasons.append(
                f"{context // 1024}k window — the most this GPU holds without "
                "spilling to the CPU"
            )
            think = bool(chosen.supports_thinking and "hard" in tags
                         and "trivial" not in tags)
            return Decision(model_id, context, think,
                            400 if think else 0, reasons,
                            requires_load=True)
        if fastest != loaded and not swap_pays_for_itself(
            usable[loaded], usable[fastest]
        ):
            model_id = loaded
            reasons.append(
                f"staying on {catalogue.label_for(model_id)} — it is already loaded, "
                f"and swapping costs ~{SWAP_COST_SECONDS:.0f}s of reload to save less"
            )
        else:
            model_id = fastest
            reasons.append(
                f"routine request — routed to the fastest model here "
                f"({usable[model_id].peak_tokens_per_second:.0f} tok/s)"
            )

    chosen = usable[model_id]

    # --- how much context --------------------------------------------------
    # One window, chosen once: the largest the GPU holds without spilling. Every
    # rung that fits measured the same speed here, so there is nothing to gain by
    # using a smaller one and a reload to lose by changing it (see above).
    context = chosen.max_context
    needed = estimate_tokens(messages) + len(user_text or "") // 4 + RESERVE_TOKENS
    reasons.append(
        f"{context // 1024}k window — the most this GPU holds without spilling to "
        f"the CPU, and every window that fits measured the same speed"
    )
    if needed > context:
        # Beyond the ceiling the answer is compaction, not a bigger window: a
        # bigger one would run on the CPU at half speed.
        reasons.append("this conversation is longer than the window, so older tool "
                       "output is being summarised rather than sent")

    # --- thinking ----------------------------------------------------------
    think = False
    budget = 0
    if chosen.supports_thinking and "hard" in tags and "trivial" not in tags:
        think = True
        # Scale the budget by measured speed: on a fast machine deliberation is
        # cheap, on a slow one it is the difference between usable and abandoned.
        budget = 200 if chosen.peak_tokens_per_second < 20 else 400
        reasons.append(f"thinking on, capped at {budget} tokens — the question is open-ended")

    # A load is required whenever the chosen model is not the resident one --
    # including when nothing is resident at all, which is the cold start, and the
    # longest silence a user ever sits through.
    return Decision(model_id, context, think, budget, reasons,
                    requires_load=loaded != model_id)
