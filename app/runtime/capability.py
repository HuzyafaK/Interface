"""What this model can be trusted with, and what follows from that.

The point the product turns on: **a 4B model is not a small trillion-parameter
model.** It is a different thing with different competencies, and a feature that
works beautifully on a frontier model can be actively harmful here — not
because it fails, but because it fails *plausibly*, and a plausible failure on
someone's files is worse than a refusal.

So features are not universal. Each one declares what the model must be able to
do for it to be honest, and the capability probe — which already measures each
model on this machine — decides whether it is offered.

Three states, and the middle one is the interesting one:

* **available** — measured reliable. Offered normally.
* **assisted** — the model alone is not reliable, but the harness closes the gap,
  so it is offered *with* that compensation and never without it.
* **withheld** — measured unreliable and nothing compensates. Not offered, and
  the reason is stated rather than the feature quietly misbehaving.

The middle state is where most of this system already lives. Neither of these
models can be trusted to do arithmetic in prose — so arithmetic is not withheld,
it is routed through `calculate`. Neither can be trusted to write correct code —
so code is not withheld, it runs in a sandbox with its own assertions. The
pattern generalises: **find the compensation before withholding the feature, and
withhold only when there is none.**

The reason this is not a settings screen: nothing here is a preference. It is a
measurement, and the user is told what was measured.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import catalogue


@dataclass(frozen=True)
class Feature:
    name: str
    summary: str
    # Probe capabilities that must read "reliable" for this to stand on its own.
    needs: tuple[str, ...] = ()
    # What the harness does when the model cannot be trusted with it alone.
    # A feature with a compensation is degraded to "assisted", never withheld.
    compensation: str = ""
    # Some features need the model itself to support something (vision, tools).
    needs_model_capability: str = ""
    # True where the compensation runs unconditionally rather than only when a
    # probe comes back weak. Code from a 4B model is never trusted, so it is
    # always sandboxed and always has to pass its own assertions — reporting
    # that as "available" would claim a reliability the design does not assume.
    always_assisted: bool = False
    # A rough floor in billions of parameters, for features that genuinely need
    # a bigger model. Used sparingly: measurement beats a size heuristic, and
    # this only applies where no probe can be written.
    min_parameters_b: float = 0.0
    # A capability of the *harness* this feature depends on. A feature whose
    # honesty rests on a compensation cannot be offered before that compensation
    # is built -- claiming "reversible in one action" while nothing records the
    # changes would be the most expensive lie in the product.
    needs_harness: tuple[str, ...] = ()


# What the harness itself can currently do. Flipped on as the machinery lands,
# so a half-built safety net never gets advertised as a finished one.
HARNESS: dict[str, bool] = {
    "sandbox": True,
    "compaction": True,
    # Built: every change the assistant makes to the workspace is recorded and
    # reversible in one action. This was the precondition for anything that runs
    # without someone watching, and it is now met.
    "journal": True,
    # Built: a standing rule can fire on a file arriving, hold at a gate rather
    # than auto-approving, and report what it did.
    "watchers": True,
    # Built: work that runs to a clock, with missed runs run late and said to be
    # late, and the machine left alone while someone is using it.
    "routines": True,
}


FEATURES: dict[str, Feature] = {
    f.name: f
    for f in [
        Feature(
            name="tool use",
            summary="Reading, writing and searching your files",
            needs=("tool use",),
            compensation="the grammar makes a malformed call unrepresentable",
        ),
        Feature(
            name="arithmetic",
            summary="Numbers and dates you can rely on",
            needs=("math in plain text",),
            compensation="every calculation is routed through a deterministic tool",
        ),
        Feature(
            name="multi-step work",
            summary="Tasks that need several steps in order",
            needs=("multi-step tool use",),
            compensation="a step that needs an unseen result stops and re-plans",
        ),
        Feature(
            name="asking when unclear",
            summary="Checking rather than guessing on vague requests",
            needs=("asking instead of guessing",),
            compensation="under-specified requests route to a model that asks",
        ),
        Feature(
            name="acting when clear",
            summary="Getting on with it when the request is specific",
            needs=("acting on clear requests",),
            compensation="search-phrased requests route to a model that searches",
        ),
        Feature(
            name="writing code",
            summary="Writing and running code",
            needs=(),
            compensation="code runs sandboxed and must pass its own assertions",
            always_assisted=True,
        ),
        Feature(
            name="reading images",
            summary="Reading screenshots, charts and scanned pages",
            needs_model_capability="vision",
        ),
        Feature(
            name="long documents",
            summary="Working across a long conversation or a large file",
            needs=(),
            compensation="older turns are summarised with a fact ledger attached",
            always_assisted=True,
        ),
        Feature(
            name="watching folders",
            summary="Acting on files as they arrive, without being asked again",
            needs=("multi-step tool use",),
            compensation="it holds at every gate instead of deciding alone, "
                         "and everything it does is reversible",
            needs_harness=("journal", "watchers"),
            # The same floor as routines, and for the same reason: this runs
            # with nobody watching.
            min_parameters_b=3.0,
            always_assisted=True,
        ),
        # Deliberately gated on size: no probe can honestly measure "will this
        # hold a plan together for twenty minutes unattended", and on a 4B model
        # the answer measured elsewhere in this project is no.
        Feature(
            name="unattended routines",
            summary="Work that runs to a schedule while you are away",
            needs=("multi-step tool use", "asking instead of guessing"),
            compensation="it never decides alone at a gate, and everything it "
                         "does is journalled and reversible in one action",
            min_parameters_b=3.0,
            needs_harness=("journal", "routines"),
            # Unconditional, like the sandbox around code. A routine's safety
            # does not rest on the model probing well; it rests on the approval
            # queue and the journal, which run every time. Reporting this as
            # "available" would claim a self-sufficiency the design never assumes.
            always_assisted=True,
        ),
    ]
}


def _parameters_b(profile) -> float:
    raw = str((profile.architecture or {}).get("parameter_size") or "")
    digits = "".join(c for c in raw if c.isdigit() or c == ".")
    try:
        return float(digits) if digits else 0.0
    except ValueError:
        return 0.0


def assess(profile, capabilities: list[dict] | None) -> dict[str, dict]:
    """For one model on this machine: what is available, assisted, or withheld.

    `capabilities` is the capability probe's readout. Without it nothing is
    withheld — an unmeasured model is treated as assisted rather than assumed
    incapable, because refusing to work until a two-minute test has run would be
    its own kind of dishonesty.
    """
    verdicts = {c["capability"]: c.get("verdict") for c in (capabilities or [])}
    model_caps = set((profile.architecture or {}).get("capabilities") or ())
    if profile.supports_tools:
        model_caps.add("tools")
    size = _parameters_b(profile)

    out: dict[str, dict] = {}
    for name, feature in FEATURES.items():
        # The harness's own gaps come first. A feature that is only honest
        # because of a compensation is not offered until that compensation
        # exists, however capable the model turns out to be.
        missing = [h for h in feature.needs_harness if not HARNESS.get(h)]
        if missing:
            out[name] = {
                "state": "withheld",
                "why": f"not built yet — this needs {', '.join(missing)} "
                       f"before it would be safe to offer",
            }
            continue

        # A hard requirement of the model itself: no compensation exists for a
        # model that cannot see.
        if feature.needs_model_capability and feature.needs_model_capability not in model_caps:
            out[name] = {
                "state": "withheld",
                "why": f"{catalogue.label_for(profile.model_id)} cannot "
                       f"{feature.needs_model_capability}",
            }
            continue

        if feature.min_parameters_b and size and size < feature.min_parameters_b:
            out[name] = {
                "state": "withheld",
                "why": f"needs a larger model than {size:g}B for this to be dependable",
            }
            continue

        weak = [c for c in feature.needs if verdicts.get(c) == "avoid"]
        mixed = [c for c in feature.needs if verdicts.get(c) == "mixed"]
        # Unmeasured is not the same as measured-good, and reporting it as
        # "available" is the overclaim this module exists to prevent. Before the
        # probe has run, a feature stands on its compensation, and says so.
        unmeasured = [c for c in feature.needs if c not in verdicts]

        if feature.always_assisted:
            out[name] = {"state": "assisted", "why": feature.compensation}
        elif unmeasured and feature.compensation:
            out[name] = {
                "state": "assisted",
                "why": f"not measured on this machine yet — until it is, "
                       f"{feature.compensation}",
            }
        elif not weak and not mixed:
            out[name] = {"state": "available", "why": ""}
        elif feature.compensation:
            out[name] = {
                "state": "assisted",
                "why": f"measured weak at {', '.join(weak + mixed)} — "
                       f"{feature.compensation}",
            }
        else:
            out[name] = {
                "state": "withheld",
                "why": f"measured unreliable at {', '.join(weak + mixed)}, and "
                       "nothing here compensates for it",
            }
    return out


def summary(assessment: dict[str, dict]) -> str:
    """One line about how much of the product this model can actually carry."""
    counts = {"available": 0, "assisted": 0, "withheld": 0}
    for entry in assessment.values():
        counts[entry["state"]] = counts.get(entry["state"], 0) + 1
    parts = [f"{counts['available']} on its own"]
    if counts["assisted"]:
        parts.append(f"{counts['assisted']} with help from the harness")
    if counts["withheld"]:
        parts.append(f"{counts['withheld']} not offered")
    return ", ".join(parts)
