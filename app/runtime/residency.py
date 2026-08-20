"""Keeping a model in the GPU, so answers start immediately.

The defect this fixes: Ollama unloads an idle model after five minutes. Every
prompt after a coffee break therefore paid a full load — ~20s of silence — and
the app looked slow when it was merely empty. `nvidia-smi` told the story
plainly: 0 MiB used, on a machine where the assistant was "running".

Two parts:

1. **Every request carries `keep_alive`**, so using the assistant keeps it warm
   rather than the clock evicting it mid-conversation.
2. **The app warms a model at startup**, so the first prompt of the day is fast
   too, not just the second.

## Which model, and how many

On a 6 GB card only one of these models fits at a time:

    qwen3.5:4b @ 16k = 3450 MB      phi4-mini @ 8k = 3461 MB     total 6911 MB

So "keep both loaded" is not available here, and residency becomes a real
choice rather than a preference. It is made from the measurements:

* Phi is faster (93 vs 58 tok/s) — worth 0.0065s per token.
* Phi's judgement is unreliable in both directions: it guesses on under-specified
  requests (0/2) and interrogates fully specific ones (0/2).

A swap costs ~5s. Phi's speed advantage repays that only after ~770 tokens, and
routing away from Phi on judgement grounds happens often. Keeping Phi resident
therefore buys a little speed on mechanical turns and pays a reload on every
request needing judgement — so the resident model is the one with the best
judgement, and speed is the tie-breaker, not the criterion.

On a card with room for both, `co_resident_plan` keeps them both warm and the
trade-off disappears entirely.
"""
from __future__ import annotations

from . import catalogue

# Ollama accepts a duration or -1 for "until something evicts it". A long finite
# TTL is used rather than -1 so that closing the app eventually frees the GPU
# instead of holding VRAM hostage until the machine reboots.
KEEP_ALIVE = "2h"

# Headroom left free for the desktop, the browser, and whatever else wants the
# card. Loading right up to the limit is how a model silently spills to the CPU.
VRAM_HEADROOM_MB = 512


def judgement_score(model_id: str) -> int:
    """How much of the router's work this model can be trusted with."""
    quirks = catalogue.quirks_for(model_id)
    return int(quirks.asks_for_clarification) + int(quirks.acts_on_specific_requests)


def choose_primary(profiles: dict) -> str | None:
    """The model to keep resident: best judgement, then fastest.

    Speed is the tie-breaker rather than the criterion, because a reload costs
    more than the speed difference recovers on any realistic answer length.
    """
    usable = {m: p for m, p in profiles.items()
              if p.supports_tools and p.peak_tokens_per_second > 0}
    if not usable:
        return None
    return max(usable, key=lambda m: (judgement_score(m), usable[m].peak_tokens_per_second))


def useful_models(profiles: dict, vram_total_mb: int) -> tuple[list[str], dict[str, str]]:
    """Split the installed models into those that can win a decision, and those
    that cannot.

    Measured over 25 consecutive real turns: **every one went to Qwen.** Not
    because of the questions, but because of the rules. Once the best-judgement
    model is resident, routine work stays on it, judgement work prefers it, and
    speed alone can never repay a swap — so the second model was never chosen,
    while still costing two minutes of first-run calibration and a slot in the
    picker that no longer exists.

    A model earns its place by being better at something, on this machine:

    * better judgement than the primary, or
    * fast enough that the swap repays itself, or
    * able to sit alongside the primary in VRAM, where a swap costs nothing.

    A model that meets none of those is not a fallback, it is a decoration.
    Saying so plainly is more useful than quietly never using it.
    """
    usable = {m: p for m, p in profiles.items()
              if p.supports_tools and p.peak_tokens_per_second > 0}
    if len(usable) <= 1:
        return list(usable), {}

    primary = choose_primary(usable)
    resident = co_resident_plan(usable, vram_total_mb)
    keep, idle = [primary], {}

    for model_id, profile in usable.items():
        if model_id == primary:
            continue
        if judgement_score(model_id) > judgement_score(primary):
            keep.append(model_id)
        elif model_id in resident:
            keep.append(model_id)  # free to keep loaded, so free to use
        elif profile.peak_tokens_per_second > usable[primary].peak_tokens_per_second * 3:
            keep.append(model_id)  # fast enough that a swap could repay itself
        else:
            idle[model_id] = (
                f"never chosen here: {catalogue.label_for(primary)} judges better "
                f"and is already loaded, and {catalogue.label_for(model_id)} is not "
                "fast enough for a swap to pay for itself"
            )
    return keep, idle


def co_resident_plan(profiles: dict, vram_total_mb: int) -> list[str]:
    """Every model that can stay loaded at once without spilling.

    Uses each profile's *measured* footprint at its chosen context, not an
    estimate — the whole point of calibration is that the real number is known.
    """
    usable = {m: p for m, p in profiles.items()
              if p.supports_tools and p.peak_tokens_per_second > 0}
    if not usable:
        return []

    def footprint(profile) -> float:
        for rung in profile.rungs:
            if rung.context == profile.max_context:
                return rung.vram_mb
        return max((r.vram_mb for r in profile.rungs), default=0.0)

    budget = max(vram_total_mb - VRAM_HEADROOM_MB, 0)
    # Best judgement first: if only one fits, it should be the one worth keeping.
    order = sorted(usable, key=lambda m: (-judgement_score(m),
                                          -usable[m].peak_tokens_per_second))
    plan, used = [], 0.0
    for model_id in order:
        cost = footprint(usable[model_id])
        if used + cost <= budget:
            plan.append(model_id)
            used += cost
    return plan or order[:1]
