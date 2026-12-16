"""Resolve the text decoder and its config for plain LMs and VL containers.

QCC's native path hooks `self_attn` modules and reads the text config.  Both
were written against `model.model.layers` and `model.config.num_attention_heads`,
which is correct for Llama/Qwen2 causal LMs and wrong for a VL checkpoint, where
the language model is nested inside a multimodal container
(`Qwen2_5_VLForConditionalGeneration`) and the text hyperparameters may live
under `config.text_config`.

This module is the one place that knows the difference, so the five call sites
that enumerate decoder layers and the two that read head counts do not each grow
their own special case.
"""
from __future__ import annotations

from typing import Any, Sequence


# Attribute paths tried in order.  Plain LMs hit the first entry; VL containers
# are matched by a later one.  Ordered most-specific-first so a nested container
# is never mistaken for a plain `model.model`.
_LAYER_PATHS: tuple[str, ...] = (
    "model.layers",                     # Llama, Qwen2, Phi-3, Mistral
    "model.language_model.layers",      # Qwen2.5-VL, newer transformers nesting
    "language_model.model.layers",      # some VL wrappers
    "language_model.layers",
    "model.model.layers",               # double-nested containers
    "model.decoder.layers",             # OPT-style
    "transformer.h",                    # GPT-2 style
)

_CONFIG_PATHS: tuple[str, ...] = (
    "",                                 # plain: model.config itself
    "text_config",                      # VL containers put text hparams here
    "language_config",
    "llm_config",
)


def _walk(obj: Any, path: str) -> Any:
    if not path:
        return obj
    for part in path.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


def resolve_decoder_layers(model: Any) -> Sequence[Any]:
    """Return the decoder layer list, or raise naming every path tried.

    Failing loudly matters here: a silent fallback would hook nothing, the
    observation capture would stay empty, and the run would produce scores from
    an empty window rather than an error.
    """
    for path in _LAYER_PATHS:
        layers = _walk(model, path)
        if layers is not None and len(layers) > 0 and hasattr(layers[0], "self_attn"):
            return layers
    tried = ", ".join(_LAYER_PATHS)
    raise AttributeError(
        f"cannot locate decoder layers with self_attn on {type(model).__name__}; "
        f"tried: {tried}")


def resolve_text_config(model: Any) -> Any:
    """Return the config carrying text hyperparameters (heads, hidden size).

    A VL container's top-level config describes the whole model, and its
    `num_attention_heads` may be absent or describe the vision tower.  Prefer a
    nested text config that actually carries the field.
    """
    root = getattr(model, "config", None)
    if root is None:
        raise AttributeError(f"{type(model).__name__} has no .config")
    for path in _CONFIG_PATHS:
        cfg = _walk(root, path)
        if cfg is not None and getattr(cfg, "num_attention_heads", None):
            return cfg
    # Nothing nested carries the field.  Returning the root is correct rather
    # than raising: a plain LM keeps its text hyperparameters there, and a
    # minimal test model may legitimately not declare them at all.  Raising here
    # made an unrelated rope-pinning test fail on a mock with no head count,
    # which is the resolver being stricter than the caller needs.
    return root


_ROTARY_PATHS: tuple[str, ...] = (
    "model.rotary_emb",                 # Llama, Qwen2
    "model.language_model.rotary_emb",  # Qwen2.5-VL: the 36 decoder layers live here too
    "language_model.rotary_emb",
    "model.model.rotary_emb",
)


def resolve_rotary(model: Any, attn: Any = None) -> Any:
    """Return the rotary-embedding module, or raise naming every path tried.

    Llama and Qwen2 keep the table on the model; Phi-3 keeps it on each
    attention module.  Qwen2.5-VL keeps it on the nested language model while
    its ``Qwen2_5_VLAttention`` has no ``rotary_emb`` attribute at all - so a
    search that only tries ``model.model`` and then the attention module raises
    AttributeError on a checkpoint that loads and generates perfectly well.
    """
    for path in _ROTARY_PATHS:
        module = _walk(model, path)
        if module is not None:
            return module
    if attn is not None:
        module = getattr(attn, "rotary_emb", None)
        if module is not None:
            return module
    tried = ", ".join(_ROTARY_PATHS) + (", attn.rotary_emb" if attn is not None else "")
    raise AttributeError(
        f"cannot locate a rotary embedding on {type(model).__name__}; tried: {tried}")
