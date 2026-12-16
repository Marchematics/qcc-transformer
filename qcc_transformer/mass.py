"""Exact prefill that also accumulates the attention each key received over the whole prompt.

The shipped compile used to rank keys with the observation window alone. That is fine for retrieval -
the question names what it wants - and fails on summarisation, where the instruction is generic and the
window carries no focus: on `gov_report` the observation-only policy kept 0.72 of Full-KV while the
blended signal kept 0.97 (measured 2026-10-21). Because the observation-only path was the default, the
released method scored 0.9632 nine-task retention while the paper reported 0.9961 - a configuration
regression, not a wrong number.

This module provides the second signal: `mass[layer][key]`, the total attention every prompt query paid
to that key.  Blending it with the observation-window score by rank is what the paper's numbers use, and
it is now the default (`RetentionConfig.fuse_blend`).

Memory: the score block is `[kv_heads, group, n_query, key_chunk]`.  Blocking the query dimension as well
as the key dimension keeps it at `O(q_block * key_chunk)`; the unblocked version asked for 4.3 GiB on a
31K prompt and OOMed.  The arithmetic is unchanged - mass is a sum over queries, and summing blockwise is
the same sum.

"""
from __future__ import annotations

import torch

from transformers import DynamicCache

from qcc_transformer.arch_resolve import (
    resolve_decoder_layers as _decoder_layers,
    resolve_text_config as _text_config,
)
from qcc_transformer.retention import forward_accepts


def model_kwargs(model, **kw):
    """Drop kwargs this model's forward does not accept."""
    return {k: v for k, v in kw.items() if v is not None and forward_accepts(model, k)}


def apply_rope(q, cos, sin):
    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), dim=-1)
    return q * cos + rotate_half(q) * sin


def prefill_with_mass(model, ids, obs, chunk, key_chunk=1024, query_stride=1):
    """Exact chunked prefill that also accumulates per-key attention statistics.

    Returns ``(cache, last_logits, tails, mass, top1)``, where ``tails`` is the
    observation-window capture of :func:`prefill_capture`, ``mass[layer]`` is the
    total attention each key received from **every** prefill query
    (``(kv_heads, L)``, the H2O statistic) and ``top1[layer]`` counts how often a
    key was the argmax key of a query (the TOVA statistic).  Both come out of the
    same forward pass that builds the cache: the query states are the chunk's own
    attention inputs and the keys are read from the cache the forward has just
    written, so neither needs a second pass over the prompt.

    Attention is evaluated in blocks of ``chunk`` queries by ``key_chunk`` keys in
    fp32 and reduced immediately, so peak memory is ``O(chunk * key_chunk)`` per
    layer instead of ``O(L^2)``.  ``query_stride`` accumulates from every n-th
    query instead of all of them: both statistics are means over queries, so a
    stride estimates the same quantity at a fraction of the cost (the sweep that
    uses it reports the stride it ran with, and the stride-1 check is in
    ``tests/test_prefill_accumulate.py``).
    """
    tails: dict[int, torch.Tensor] = {}
    hidden_chunk: dict[int, torch.Tensor] = {}
    handles = []
    for i, layer in enumerate(_decoder_layers(model)):
        def make(idx):
            def hook(module, args, kwargs, output):
                h = args[0] if args else kwargs.get("hidden_states")
                h = h.detach()
                prev = tails.get(idx)
                tails[idx] = h if prev is None else torch.cat([prev, h], dim=1)[:, -obs:, :]
                hidden_chunk[idx] = h
            return hook
        handles.append(layer.self_attn.register_forward_hook(make(i), with_kwargs=True))

    num_heads = _text_config(model).num_attention_heads
    kv_heads = model.config.num_key_value_heads
    group = num_heads // kv_heads
    head_dim = _decoder_layers(model)[0].self_attn.head_dim
    L = ids.shape[1]
    device = ids.device
    mass = [torch.zeros(kv_heads, L, device=device) for _ in _decoder_layers(model)]
    top1 = [torch.zeros(kv_heads, L, device=device) for _ in _decoder_layers(model)]
    cache = DynamicCache()
    last_logits = None
    try:
        for start in range(0, L, chunk):
            end = min(L, start + chunk)
            seg = ids[:, start:end]
            positions = torch.arange(start, end, device=device)
            mask = torch.ones(1, end, device=device, dtype=torch.long)
            extra = ({"logits_to_keep": 1}
                     if forward_accepts(model, "logits_to_keep") else {})
            o = model(seg, **model_kwargs(model, past_key_values=cache, attention_mask=mask,
                                          position_ids=positions.unsqueeze(0),
                                          cache_position=positions, use_cache=True, **extra))
            last_logits = o.logits[:, -1:]
            # the strided query positions are reused by every layer of this chunk,
            # so they must not mutate the full position vector `positions`
            q_positions = positions[::query_stride] if query_stride > 1 else positions
            for layer_idx, layer in enumerate(_decoder_layers(model)):
                hidden = hidden_chunk[layer_idx]
                n = hidden.shape[1]
                attn = layer.self_attn
                q = attn.q_proj(hidden[0]).view(n, num_heads, head_dim).transpose(0, 1)
                if query_stride > 1:
                    q = q[:, ::query_stride, :].contiguous()
                cos, sin = model.model.rotary_emb(hidden, positions.unsqueeze(0))
                cos, sin = cos[0].unsqueeze(0), sin[0].unsqueeze(0)
                if query_stride > 1:
                    cos = cos[:, ::query_stride, :]
                    sin = sin[:, ::query_stride, :]
                q = apply_rope(q, cos, sin)
                n = q.shape[1]
                q = q.reshape(kv_heads, group, n, head_dim).float()
                keys = cache.layers[layer_idx].keys[0]
                key_pos = torch.arange(end, device=device)
                # Query blocks, not just key chunks.  The score block is
                # [kv_heads, group, n, key_chunk]; at n = prefill_chunk = 8192 and
                # key_chunk = 4096 that is 4.3 GiB for an 8x4 model, which is what made every
                # `blend_lex` run OOM on its first prompt.  The docstring's
                # O(chunk * key_chunk) omitted the head factors.  Blocking the query dimension
                # too keeps the arithmetic identical and bounds peak memory.
                q_block = 512
                for qs in range(0, n, q_block):
                    qe_ = min(n, qs + q_block)
                    q_sub = q[..., qs:qe_, :]
                    qpos_sub = q_positions[qs:qe_]
                    m = qe_ - qs
                    running_max = torch.full((kv_heads, group, m), float("-inf"), device=device)
                    running_idx = torch.zeros(kv_heads, group, m, device=device, dtype=torch.long)
                    denom = torch.zeros(kv_heads, group, m, device=device)
                    for ks in range(0, end, key_chunk):
                        ke = min(end, ks + key_chunk)
                        sc = torch.einsum("hgod,hld->hgol", q_sub, keys[:, ks:ke].float()) * attn.scaling
                        valid = key_pos[ks:ke][None, :] <= qpos_sub[:, None]
                        sc = sc.masked_fill(~valid[None, None, :, :], float("-inf"))
                        block_max, block_arg = sc.max(dim=-1)
                        new_max = torch.maximum(running_max, block_max)
                        safe = torch.where(torch.isfinite(new_max), new_max,
                                           torch.zeros_like(new_max))
                        denom = (denom * torch.exp(running_max - safe)
                                 + torch.exp(sc - safe.unsqueeze(-1)).sum(dim=-1))
                        better = block_max > running_max
                        running_max = torch.where(better, block_max, running_max)
                        running_idx = torch.where(better, block_arg + ks, running_idx)
                    final_max = torch.where(torch.isfinite(running_max), running_max,
                                            torch.zeros_like(running_max))
                    norm = torch.where(denom > 0, denom, torch.ones_like(denom))
                    for ks in range(0, end, key_chunk):
                        ke = min(end, ks + key_chunk)
                        sc = torch.einsum("hgod,hld->hgol", q_sub, keys[:, ks:ke].float()) * attn.scaling
                        valid = key_pos[ks:ke][None, :] <= qpos_sub[:, None]
                        sc = sc.masked_fill(~valid[None, None, :, :], float("-inf"))
                        mass[layer_idx][:, ks:ke] += (
                            torch.exp(sc - final_max.unsqueeze(-1)) / norm.unsqueeze(-1)
                        ).sum(dim=(1, 2))
                    live = running_max > float("-inf")
                    if bool(live.any()):
                        counts = torch.zeros(kv_heads, L, device=device)
                        for head in range(kv_heads):
                            counts[head].scatter_add_(
                                0, running_idx[head].clamp(0, L - 1).reshape(-1),
                                live[head].reshape(-1).float())
                        top1[layer_idx] += counts
    finally:
        for h in handles:
            h.remove()
    return cache, last_logits, tails, mass, top1




def rank_normalize(scores: torch.Tensor) -> torch.Tensor:
    """Map one score row to ranks in [0, 1].

    The two filler signals have different magnitudes and shapes, so blending raw values would let one
    dominate by scale.  Ranks are scale-free, and a rank blend is what "half of each ranking" means.
    """
    order = scores.argsort(dim=-1)
    ranks = torch.empty_like(order, dtype=torch.float32)
    positions = torch.arange(scores.shape[-1], device=scores.device, dtype=torch.float32)
    positions = positions / max(1, scores.shape[-1] - 1)
    ranks.scatter_(-1, order, positions.expand_as(order))
    return ranks


def blend_rank(primary: torch.Tensor, secondary: torch.Tensor, alpha: float) -> torch.Tensor:
    """`(1 - alpha) * rank(primary) + alpha * rank(secondary)`."""
    return (1.0 - alpha) * rank_normalize(primary) + alpha * rank_normalize(secondary)
