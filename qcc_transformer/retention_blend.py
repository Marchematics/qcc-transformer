"""Accumulated-prefill ranking for the packaged ``blend_lex`` policy.

The exact model prefill remains in :mod:`qcc_transformer.retention`. Hooks only
observe its per-chunk attention inputs and updated cache; they do not replace
attention or add another model forward. The statistics require two blocked
query/key contractions per chunk, so their compile cost is not decode speed.
"""

from __future__ import annotations

import torch


def _rank_normalize(scores: torch.Tensor) -> torch.Tensor:
    order = scores.argsort(dim=-1)
    ranks = torch.empty_like(order, dtype=torch.float32)
    positions = torch.arange(scores.shape[-1], device=scores.device, dtype=torch.float32)
    positions = positions / max(1, scores.shape[-1] - 1)
    ranks.scatter_(-1, order, positions.expand_as(order))
    return ranks


def blend_scores(primary: list[torch.Tensor], secondary: list[torch.Tensor],
                 alpha: float = 0.5, mode: str = "mean") -> list[torch.Tensor]:
    """Use the same rank blend as the measured offline benchmark policy."""
    if mode not in ("mean", "union"):
        raise ValueError(f"unknown blend mode: {mode}")
    if not 0 <= alpha <= 1:
        raise ValueError("blend_alpha must be between 0 and 1")
    if len(primary) != len(secondary):
        raise ValueError("blend signals must have the same number of layers")
    blended = []
    for observation, mass in zip(primary, secondary):
        if observation.shape != mass.shape:
            raise ValueError("blend signals must have identical per-layer shapes")
        a, b = _rank_normalize(observation), _rank_normalize(mass)
        blended.append(torch.minimum(a, b) if mode == "union"
                       else (1.0 - alpha) * a + alpha * b)
    return blended


@torch.no_grad()
def prefill_with_mass(model, input_ids: torch.Tensor, config, *, cache=None,
                      forward_kwargs: dict | None = None, length: int | None = None):
    """Exact packaged prefill plus per-key attention mass from every query.

    Mass is reduced over grouped query heads and prompt queries, without a
    softmax over either axis. Key and query blocking bound temporary storage;
    the 512-query block matches the benchmark's measured implementation.
    """
    # Imported at call time so the public retention module need not depend on
    # benchmark code, and its normal prefill is the single source of truth.
    from qcc_transformer.retention import (
        _apply_rope, _cos_sin, _decoder_layers, _head_dim, _query_states,
        _scaling, _text_config, prefill_capture,
    )

    if config.key_chunk <= 0 or config.prefill_chunk <= 0:
        raise ValueError("prefill_chunk and key_chunk must be positive")
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("accumulated prefill requires one nonempty input row")
    length = int(input_ids.shape[1] if length is None else length)
    layers = _decoder_layers(model)
    text_config = _text_config(model)
    num_heads = text_config.num_attention_heads
    kv_heads = getattr(text_config, "num_key_value_heads", num_heads)
    group = num_heads // kv_heads
    mass = [torch.zeros(kv_heads, length, device=input_ids.device) for _ in layers]
    hidden_chunk: dict[int, torch.Tensor] = {}
    handles = []

    def capture(idx):
        def hook(module, args, kwargs, output):
            hidden_chunk[idx] = (args[0] if args else kwargs["hidden_states"]).detach()
        return hook

    def accumulate(module, args, kwargs, output):
        current_cache = kwargs["past_key_values"]
        end = int(current_cache.get_seq_length())
        for layer_idx, layer in enumerate(layers):
            hidden = hidden_chunk[layer_idx]
            n = hidden.shape[1]
            attn = layer.self_attn
            head_dim = _head_dim(model, attn)
            query = _query_states(attn, hidden[0], num_heads, head_dim)
            positions = torch.arange(end - n, end, device=hidden.device)
            cos, sin = _cos_sin(model, attn, hidden, positions)
            query = _apply_rope(query, cos, sin).reshape(kv_heads, group, n, head_dim).float()
            keys = current_cache.layers[layer_idx].keys[0, :, :end]
            key_positions = torch.arange(end, device=hidden.device)
            scale = _scaling(attn, head_dim)
            for qs in range(0, n, 512):
                qe = min(n, qs + 512)
                q = query[..., qs:qe, :]
                q_positions = positions[qs:qe]
                shape = (kv_heads, group, qe - qs)
                maximum = torch.full(shape, float("-inf"), device=hidden.device)
                denominator = torch.zeros_like(maximum)
                for ks in range(0, end, config.key_chunk):
                    ke = min(end, ks + config.key_chunk)
                    scores = torch.einsum("hgod,hld->hgol", q, keys[:, ks:ke].float()) * scale
                    valid = key_positions[ks:ke][None, :] <= q_positions[:, None]
                    scores = scores.masked_fill(~valid[None, None, :, :], float("-inf"))
                    block_max = scores.amax(dim=-1)
                    new_max = torch.maximum(maximum, block_max)
                    safe = torch.where(torch.isfinite(new_max), new_max, torch.zeros_like(new_max))
                    denominator = (denominator * torch.exp(maximum - safe)
                                   + torch.exp(scores - safe.unsqueeze(-1)).sum(dim=-1))
                    maximum = torch.where(block_max > maximum, block_max, maximum)
                safe = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
                norm = torch.where(denominator > 0, denominator, torch.ones_like(denominator))
                for ks in range(0, end, config.key_chunk):
                    ke = min(end, ks + config.key_chunk)
                    scores = torch.einsum("hgod,hld->hgol", q, keys[:, ks:ke].float()) * scale
                    valid = key_positions[ks:ke][None, :] <= q_positions[:, None]
                    scores = scores.masked_fill(~valid[None, None, :, :], float("-inf"))
                    mass[layer_idx][:, ks:ke] += (
                        torch.exp(scores - safe.unsqueeze(-1)) / norm.unsqueeze(-1)
                    ).sum(dim=(1, 2))
        hidden_chunk.clear()

    try:
        for idx, layer in enumerate(layers):
            handles.append(layer.self_attn.register_forward_hook(capture(idx), with_kwargs=True))
        handles.append(model.register_forward_hook(accumulate, with_kwargs=True))
        cache, logits, captured = prefill_capture(
            model, input_ids, config.observation_window, config.prefill_chunk,
            cache=cache, forward_kwargs=forward_kwargs)
    finally:
        for handle in handles:
            handle.remove()
    return cache, logits, captured, mass
