"""The Runtime Profile: a compiled, measured contract between this machine and
this model.

This is the layer the project is actually about. A local model is a component,
like a CPU is a component; what makes a component usable is a system that knows
its limits and operates it correctly without asking the owner to. Every number
here is measured on the machine it will run on, then cached, then re-derived
automatically when anything it depends on changes.

**Why measurement rather than arithmetic.** The KV-cache size of a context
window is computable from the model's architecture, and `catalogue` computes it.
But the number that matters is not "how big is the cache", it is "does the whole
thing still fit in VRAM, or did the runtime quietly spill layers to the CPU."
That depends on the driver, the quantisation, what else has a claim on the card,
and how the runtime chose to split the model. It is not predictable. It is
trivially observable.

Measured on the development machine (RTX 2060, 6 GB), qwen3.5:4b:

    context 2048  -> 100% on GPU, 57 tok/s
    context 8192  -> 100% on GPU, 60 tok/s
    context 32768 ->  76% on GPU, 29 tok/s   <- half speed, silently

Nothing in a normal local setup tells the user that third row exists. They set a
big context because bigger sounds better, lose half their speed, and conclude
that local models are slow. That is the hardware anxiety, and it is a solvable
engineering problem, not a fact of life.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

import httpx

from . import catalogue, endpoint, hardware

# Bumping this invalidates every cached profile — for when the calibration logic
# itself changes and old measurements no longer mean the same thing.
CALIBRATION_VERSION = 3

# Rungs, smallest first. A ladder rather than a single number, because the right
# context for a two-line question is not the right context for a long session.
CONTEXT_LADDER = [2048, 4096, 8192, 16384, 32768, 65536, 131072]

# Leave the GPU room for the desktop compositor and whatever else the user runs.
VRAM_HEADROOM_MB = 384


@dataclass
class Rung:
    context: int
    fits_on_gpu: bool
    vram_mb: float
    gpu_fraction: float
    tokens_per_second: float
    load_seconds: float

    @property
    def healthy(self) -> bool:
        return self.fits_on_gpu and self.tokens_per_second > 0


@dataclass
class RuntimeProfile:
    """Everything the system needs to operate one model on one machine."""

    model_id: str
    machine_fingerprint: str
    model_fingerprint: str
    calibration_version: int
    created_at: float

    architecture: dict
    machine: dict
    rungs: list[Rung] = field(default_factory=list)

    # Derived operating policy.
    max_context: int = 4096          # largest rung that stays fully on the GPU
    default_context: int = 4096      # where an ordinary turn starts
    peak_tokens_per_second: float = 0.0
    supports_tools: bool = True
    supports_thinking: bool = False
    thinking_default_on: bool = False
    tested: bool = False
    notes: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["rungs"] = [asdict(r) for r in self.rungs]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "RuntimeProfile":
        rungs = [Rung(**r) for r in d.pop("rungs", [])]
        return cls(rungs=rungs, **d)

    def rung_for(self, needed_tokens: int) -> int:
        """The smallest healthy rung that holds this much context.

        Adaptive context: a short turn runs in a small window, which allocates
        less cache and prefills faster. The window grows only when the
        conversation actually needs it, and never past what stays on the GPU.
        """
        for rung in self.rungs:
            if rung.healthy and rung.context >= needed_tokens:
                return rung.context
        return self.max_context

    def is_stale(self, machine: hardware.Machine, model_fingerprint: str) -> bool:
        """A profile is a claim about a specific world. When the world changes —
        a GPU swap, a model update, a new calibration — the claim expires on its
        own. The user is never asked to re-run anything."""
        return (
            self.machine_fingerprint != machine.fingerprint()
            or self.model_fingerprint != model_fingerprint
            or self.calibration_version != CALIBRATION_VERSION
        )

    def headline(self) -> str:
        """The honest expectation-setter, in plain language."""
        speed = self.peak_tokens_per_second
        if speed <= 0:
            return "Not calibrated yet."
        pace = "about as fast as you can read" if speed > 25 else "steady, but you will see it type"
        return (
            f"{catalogue.label_for(self.model_id)} runs at ~{speed:.0f} words a second here — "
            f"{pace}. It can hold about {self.max_context // 1024}k tokens of context "
            f"(~{self.max_context * 3 // 4000}k words) entirely on the GPU."
        )


# ------------------------------------------------------------------ measuring

async def _base() -> str:
    url = await endpoint.resolve()
    if url is None:
        raise RuntimeError(endpoint.diagnosis())
    return url


async def _show(model_id: str) -> dict:
    from ..ollama_client import request_with_retry

    resp = await request_with_retry("POST", "/api/show", json={"model": model_id}, timeout=30)
    resp.raise_for_status()
    return resp.json()


async def _loaded_state(model_id: str) -> tuple[float, float]:
    """(total_mb, vram_mb) for the currently loaded model, straight from Ollama."""
    from ..ollama_client import request_with_retry

    resp = await request_with_retry("GET", "/api/ps", timeout=15)
    resp.raise_for_status()
    for entry in resp.json().get("models", []):
        if entry.get("model") == model_id or entry.get("name") == model_id:
            return (entry.get("size", 0) / 2 ** 20, entry.get("size_vram", 0) / 2 ** 20)
    return (0.0, 0.0)


async def _measure_rung(model_id: str, context: int) -> Rung:
    """Load the model at this context and observe what actually happened."""
    payload = {
        "model": model_id,
        "prompt": "Reply with the single word: ready.",
        "stream": False,
        "options": {"num_ctx": context, "num_predict": 24, "temperature": 0},
    }
    from ..ollama_client import request_with_retry

    resp = await request_with_retry("POST", "/api/generate", json=payload, timeout=300)
    resp.raise_for_status()
    data = resp.json()

    total_mb, vram_mb = await _loaded_state(model_id)
    eval_count = data.get("eval_count") or 0
    eval_ns = data.get("eval_duration") or 0
    tps = (eval_count / (eval_ns / 1e9)) if eval_count and eval_ns else 0.0
    fraction = (vram_mb / total_mb) if total_mb else 0.0

    return Rung(
        context=context,
        # 99% rather than 100%: a rounding sliver is not a spill.
        fits_on_gpu=fraction >= 0.99,
        vram_mb=round(vram_mb, 1),
        gpu_fraction=round(fraction, 3),
        tokens_per_second=round(tps, 1),
        load_seconds=round((data.get("load_duration") or 0) / 1e9, 2),
    )


async def calibrate(model_id: str, machine: hardware.Machine | None = None,
                    on_step=None) -> RuntimeProfile:
    """Walk the ladder until the model stops fitting, then stop.

    Climbing rather than binary-searching is deliberate: each rung is a real
    measurement the user benefits from seeing, and the walk stops at the first
    failure, so a small card pays for two probes rather than seven.
    """
    machine = machine or hardware.detect()
    show = await _show(model_id)
    arch = catalogue.parse_architecture(model_id, show)
    quirks = catalogue.quirks_for(model_id)

    rungs: list[Rung] = []
    ceiling = min(arch.trained_context, CONTEXT_LADDER[-1])

    for context in CONTEXT_LADDER:
        if context > ceiling:
            break
        if on_step:
            on_step(context)
        try:
            rung = await _measure_rung(model_id, context)
        except Exception:
            break
        rungs.append(rung)
        if not rung.fits_on_gpu:
            # Past the first spill everything above is worse; measuring it would
            # cost the user a minute to learn nothing.
            break

    healthy = [r for r in rungs if r.healthy]
    max_context = healthy[-1].context if healthy else (rungs[0].context if rungs else 2048)
    peak = max((r.tokens_per_second for r in healthy), default=0.0)

    # Start an ordinary turn a rung below the ceiling when there is room: most
    # turns are short, and a smaller window prefills faster.
    default_context = max_context
    if len(healthy) >= 2:
        default_context = healthy[max(0, len(healthy) - 2)].context

    return RuntimeProfile(
        model_id=model_id,
        machine_fingerprint=machine.fingerprint(),
        model_fingerprint=arch.fingerprint(),
        calibration_version=CALIBRATION_VERSION,
        created_at=time.time(),
        architecture=asdict(arch),
        machine=machine.to_dict(),
        rungs=rungs,
        max_context=max_context,
        default_context=default_context,
        peak_tokens_per_second=peak,
        supports_tools=arch.supports_tools,
        supports_thinking=arch.supports_thinking,
        thinking_default_on=not quirks.thinking_default_off,
        tested=catalogue.is_tested(model_id),
        notes=quirks.notes,
    )


# -------------------------------------------------------------------- caching

_MEMO: dict[str, RuntimeProfile] = {}


async def get(model_id: str, force: bool = False, on_step=None) -> RuntimeProfile:
    """Return a valid profile, calibrating only when there isn't one.

    This is the "user forgets about maintenance" property: staleness is detected
    from the world, not from a version the user has to notice.
    """
    from .. import store

    machine = hardware.detect()

    if not force:
        cached = _MEMO.get(model_id)
        if cached is None and (raw := store.load_profile(model_id)):
            try:
                cached = RuntimeProfile.from_dict(json.loads(raw))
            except Exception:
                cached = None
        if cached is not None:
            try:
                fingerprint = catalogue.parse_architecture(
                    model_id, await _show(model_id)
                ).fingerprint()
            except Exception:
                fingerprint = cached.model_fingerprint  # Ollama down: keep what we have
            if not cached.is_stale(machine, fingerprint):
                _MEMO[model_id] = cached
                return cached

    profile = await calibrate(model_id, machine, on_step=on_step)
    _MEMO[model_id] = profile
    store.save_profile(model_id, json.dumps(profile.to_dict()))
    return profile


def cached(model_id: str) -> RuntimeProfile | None:
    return _MEMO.get(model_id)


# What is resident on the GPU right now. Cached briefly: the router asks on every
# turn, and a reload takes seconds, so sub-second staleness cannot matter.
_LOADED: tuple[float, str | None] = (0.0, None)


async def currently_loaded() -> str | None:
    """The model Ollama has in memory, or None."""
    global _LOADED
    if time.time() - _LOADED[0] < 2.0:
        return _LOADED[1]
    try:
        from ..ollama_client import request_with_retry

        resp = await request_with_retry("GET", "/api/ps", timeout=6)
        models = resp.json().get("models", [])
        name = (models[0].get("model") or models[0].get("name")) if models else None
    except Exception:
        name = _LOADED[1]
    _LOADED = (time.time(), name)
    return name
