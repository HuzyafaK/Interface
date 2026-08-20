"""What model is this, and what do we already know about it.

Model-agnostic by construction, in two layers:

1. **Introspection.** Every GGUF exposes its own architecture through Ollama's
   `/api/show`: layer count, head counts, head dimensions, trained context,
   quantisation, capabilities. That is enough to reason about any model the user
   pulls, including ones this codebase has never heard of.

2. **A curated list**, for the models we have actually tested, carrying the
   things introspection cannot tell you — that this one melts down with thinking
   left on, that this one never asks for clarification. Known models get known
   fixes; unknown models get sane derived defaults and a clear "untested" label
   rather than a refusal.

The user can pull any model of any size. We just stop pretending we know things
about it that we do not.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelQuirks:
    """Behaviour that introspection cannot reveal — only testing can."""

    # Validated finding #4: Qwen burns its whole budget on visible reasoning.
    thinking_default_off: bool = True
    # Some models never ask for clarification; they guess. Measured, per model.
    asks_for_clarification: bool = True
    # And some ask when nothing is unclear. Measured separately, because the two
    # are not opposites: a model can do both, asking at the wrong moment in each
    # direction, which is exactly what Phi-4 mini does.
    acts_on_specific_requests: bool = True
    notes: str = ""


@dataclass(frozen=True)
class SupportedModel:
    id: str                      # the Ollama tag
    label: str
    family: str
    tested: bool = True
    quirks: ModelQuirks = field(default_factory=ModelQuirks)


# Models this build has been exercised against. Adding one is a claim that
# someone ran the eval suite and the capability probe against it.
SUPPORTED: dict[str, SupportedModel] = {
    m.id: m
    for m in [
        SupportedModel(
            id="qwen3.5:4b", label="Qwen3.5 4B", family="qwen",
            quirks=ModelQuirks(
                thinking_default_off=True,
                asks_for_clarification=True,
                notes="Strong on ambiguous requests: asks instead of guessing. "
                      "Leave thinking off unless the task is genuinely hard — with it on "
                      "and uncapped it loops.",
            ),
        ),
        SupportedModel(
            id="phi4-mini:latest", label="Phi-4 mini", family="phi",
            quirks=ModelQuirks(
                thinking_default_off=True,
                asks_for_clarification=False,
                acts_on_specific_requests=False,
                notes="Fast, and as good as anything here on direct tool use. But its "
                      "clarifying behaviour is uncorrelated with ambiguity: it guesses on "
                      "under-specified requests (0/2) and asks pointless questions on "
                      "fully specific search requests (3/3). Route both kinds elsewhere.",
            ),
        ),
        # Known-good families we have policies for; present so the picker can
        # recommend them, marked untested until someone actually runs the suite.
        SupportedModel(id="llama3.2:3b", label="Llama 3.2 3B", family="llama", tested=False),
        SupportedModel(id="qwen2.5:7b", label="Qwen2.5 7B", family="qwen", tested=False),
        SupportedModel(id="mistral:7b", label="Mistral 7B", family="mistral", tested=False),
        SupportedModel(id="gemma2:2b", label="Gemma 2 2B", family="gemma", tested=False),
    ]
}


@dataclass(frozen=True)
class ModelArchitecture:
    """Derived from the GGUF itself, so it works for models we have never seen."""

    model_id: str
    digest: str
    family: str
    parameter_size: str
    quantisation: str
    trained_context: int
    layers: int
    kv_heads: int
    head_dim: int
    capabilities: tuple[str, ...]

    @property
    def supports_tools(self) -> bool:
        return "tools" in self.capabilities

    @property
    def supports_thinking(self) -> bool:
        return "thinking" in self.capabilities

    def kv_bytes_per_token(self, bits: int = 16) -> int:
        """K and V, every layer, every KV head. The reason big context costs VRAM."""
        return 2 * self.layers * self.kv_heads * self.head_dim * (bits // 8)

    def kv_mb_at(self, context: int, bits: int = 16) -> float:
        return self.kv_bytes_per_token(bits) * context / (1024 ** 2)

    def fingerprint(self) -> str:
        return f"{self.model_id}@{self.digest[:12]}"


def parse_architecture(model_id: str, show: dict) -> ModelArchitecture:
    """Read the architecture out of `/api/show`, for any GGUF."""
    info = show.get("model_info") or {}
    details = show.get("details") or {}
    family = details.get("family") or "unknown"

    def key(suffix: str, default=None):
        # Keys are namespaced by architecture, e.g. "qwen35.block_count".
        for k, v in info.items():
            if k.endswith(suffix) and not k.startswith("tokenizer") and "vision" not in k:
                if v is not None:
                    return v
        return default

    layers = int(key("block_count", 32) or 32)
    heads = int(key("attention.head_count", 32) or 32)
    # Grouped-query attention: KV heads may be far fewer than query heads, and
    # when the GGUF omits the key it means no grouping, i.e. one KV head each.
    kv_heads = int(key("attention.head_count_kv", heads) or heads)
    embedding = int(key("embedding_length", heads * 128) or heads * 128)
    # Prefer the explicit head dimension; fall back to the classic derivation.
    head_dim = int(key("attention.key_length", 0) or 0) or max(embedding // max(heads, 1), 1)

    return ModelArchitecture(
        model_id=model_id,
        digest=show.get("digest") or details.get("parent_model") or model_id,
        family=family,
        parameter_size=details.get("parameter_size") or "?",
        quantisation=details.get("quantization_level") or "?",
        trained_context=int(key("context_length", 8192) or 8192),
        layers=layers,
        kv_heads=kv_heads,
        head_dim=head_dim,
        capabilities=tuple(show.get("capabilities") or ()),
    )


def quirks_for(model_id: str) -> ModelQuirks:
    entry = SUPPORTED.get(model_id)
    return entry.quirks if entry else ModelQuirks(notes="Untested model: defaults applied.")


def label_for(model_id: str) -> str:
    entry = SUPPORTED.get(model_id)
    if entry:
        return entry.label
    return model_id.split(":")[0].replace("-", " ").title()


def is_tested(model_id: str) -> bool:
    entry = SUPPORTED.get(model_id)
    return bool(entry and entry.tested)
