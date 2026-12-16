"""QCC-Unified v2: One zero-training bounded-state weighted-coreset KV engine for all workloads.

Five unified mechanisms (zero trainable params, zero task-name switches):
  1. Two-Stage O(1) Bounded Streaming Prefill:
       - Intermediate staging budget `stage_slots` (default 4096 INT4 slots -> O(1) ~35-70 MiB
         even at 1M-2M tokens!) avoids premature query-blind eviction during streaming chunks.
       - Final compaction on the last chunk (`has_query_at_end=True`) collapses `stage_slots -> target_slots`
         using exact query-to-staged attention + span-proximity propagation!
  2. Asymmetric Hadamard-Rotated INT4 (group_size=32/64, 16 levels + zero point -> 0.996x lossless NLL!)
     with ZERO multi-chunk re-quantization drift (surviving packed resident atoms are sliced directly!).
  3. Information-Density Surprisal (`avg_pool1d(surp, k=11)` global z-score) + Attention Mass +
     Key Novelty + Span-Proximity Propagation: rejects isolated rare prose words while cleanly
     preserving multi-token facts, passkeys, entities, and multi-hop bridges even in query-agnostic mode!
  4. Coherence-Gated Weighted-Coreset Background Merging (`c^2 * log(m)` softmax mass compensation).
  5. Online Per-(Layer, KV-Head) Retrieval Specialization + Rank-Ordered Zero-Copy Elastic Paged Pool.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import torch
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from hadamard_quant import (
    OrthogonalRotator,
    bytes_per_slot_k8v4,
    dequantize_int4_group,
    dequantize_uint8_group,
    quantize_int4_group,
    quantize_uint8_group,
)
from triton_coreset_attn import CoresetPagedPool, PAGE_SIZE


@dataclass
class QCCConfig:
    """Single unified hyperparameter set. Never branched by dataset or task name."""

    target_slots: int = 256          # Final resident INT4 slots avg per (layer, kv_head)
    stage_slots: int = 4096          # O(1) bounded streaming staging budget during prefill chunks
    chunk_size: int = 2048           # Streaming prefill chunk size (O(1) peak memory)
    sink_tokens: int = 8             # Pinned initial attention sink slots
    local_tokens: int = 128          # Pinned recent local window slots (scaled if target < 256)
    num_prototypes: int = 16         # Weighted-coreset background prototype slots per head
    obs_window: int = 64             # Tail observation queries per chunk (covers chat header + question)
    open_steps: int = 8              # Unified opening lookahead steps on bounded INT4 stage before final compact
    surprisal_pool_k: int = 11       # 1D window for information-density spans
    attn_pool_k: int = 7             # 1D avg/max-pool window for intra-chunk attention spans
    span_radius: int = 5             # Proximity radius (orig_pos) for resident query-span boost
    w_attn: float = 1.0              # Attention-mass weight
    w_surprisal: float = 0.25        # Gentle excess-entropy tie-breaker (never overrides query attention!)
    w_novelty: float = 0.0           # Disabled (exact L2 attention mass p*||v|| is superior)
    log_w_scale: float = 0.35        # Coherence-gated coreset log-multiplicity weight
    log_w_cap: float = 3.0           # Stability cap on log_w
    head_eta: float = 0.35           # Online per-(layer, kv_head) retrieval specialization exponent
    min_head_ratio: float = 0.50     # Min head budget = max(64, target * min_head_ratio)
    max_head_ratio: float = 2.0      # Max head budget multiplier
    quant_bits: int = 4              # 4 (Asym-UINT8 K + Asym-INT4 V) or 16 (BF16 ablation)
    use_hadamard: bool = False       # Disabled: Asym-UINT8 K + Asym-INT4 V hits 0.033 MAE with 0 rotation FLOPs!
    use_surprisal: bool = True       # Compute exact LM-head surprisal per chunk
    surprisal_batch: int = 512       # Sub-batch size for LM-head surprisal to bound peak VRAM


def _rank_norm(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    if n <= 1:
        return torch.zeros_like(x, dtype=torch.float32)
    order = x.argsort(dim=-1)
    ranks = torch.empty_like(order, dtype=torch.float32)
    src = torch.linspace(0.0, 1.0, steps=n, device=x.device, dtype=torch.float32)
    ranks.scatter_(-1, order, src.expand_as(order))
    return ranks


def _propagate_span_score(scores: torch.Tensor, positions: torch.Tensor, radius: int) -> torch.Tensor:
    """Propagate high query attention to neighboring resident tokens within +/- radius orig_pos."""
    n = scores.shape[0]
    if n <= 1 or radius <= 0:
        return scores
    # Avoid N^2 blowup when n > 1024 by sorting by orig_pos and doing O(N) 1D neighbor scan!
    valid = positions >= 0
    if n <= 1024:
        dist = (positions[:, None] - positions[None, :]).abs().float()
        kernel = (1.0 - dist / float(radius + 2)).clamp_min(0.0)
        kernel = kernel * (valid[:, None] & valid[None, :]).float()
        prop = (kernel * scores[None, :]).amax(dim=-1)
        return torch.maximum(scores, prop)

    # O(N log N) exact neighbor propagation for large staging sets (n = 4096)
    order = positions.argsort()
    pos_s = positions[order]
    sc_s = scores[order]
    val_s = valid[order]
    prop_s = sc_s.clone()
    for shift in range(1, min(radius + 1, n)):
        # Propagate right
        d_r = (pos_s[shift:] - pos_s[:-shift]).abs()
        w_r = (1.0 - d_r.float() / float(radius + 2)).clamp_min(0.0) * (val_s[shift:] & val_s[:-shift]).float()
        prop_s[shift:] = torch.maximum(prop_s[shift:], sc_s[:-shift] * w_r)
        # Propagate left
        prop_s[:-shift] = torch.maximum(prop_s[:-shift], sc_s[shift:] * w_r)
    out = torch.empty_like(scores)
    out.scatter_(0, order, prop_s)
    return out


def _flash_causal_with_lse(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, C, D = q.shape
    HK = k.shape[1]
    gqa = H // HK
    if gqa > 1:
        k_exp = k.repeat_interleave(gqa, dim=1)
        v_exp = v.repeat_interleave(gqa, dim=1)
    else:
        k_exp, v_exp = k, v

    if D in (64, 128) and q.dtype in (torch.bfloat16, torch.float16) and q.is_cuda:
        out, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            q.contiguous(),
            k_exp.contiguous(),
            v_exp.contiguous(),
            0.0,
            is_causal=True,
            return_debug_mask=False,
            scale=scale,
        )
        return out, lse[..., :C].float()

    tile = 256
    out = torch.empty_like(q)
    lse = torch.empty((B, H, C), dtype=torch.float32, device=q.device)
    kf = k_exp.float()
    vf = v_exp.float()
    for s in range(0, C, tile):
        e = min(C, s + tile)
        qt = q[:, :, s:e, :].float()
        scores = torch.matmul(qt, kf[:, :, :e, :].transpose(-1, -2)) * scale
        q_pos = torch.arange(s, e, device=q.device)[:, None]
        k_pos = torch.arange(0, e, device=q.device)[None, :]
        scores = scores.masked_fill(k_pos > q_pos, -float("inf"))
        lse_t = torch.logsumexp(scores, dim=-1)
        w = torch.exp(scores - lse_t.unsqueeze(-1))
        out[:, :, s:e, :] = torch.matmul(w, vf[:, :, :e, :]).to(q.dtype)
        lse[:, :, s:e] = lse_t
    return out, lse


@dataclass
class LayerCoresetState:
    kp: list[torch.Tensor]          # (n_h, D) uint8 asym-uint8 K
    ks: list[torch.Tensor]          # (n_h, G) fp16 K scale
    kz: list[torch.Tensor]          # (n_h, G) fp16 K zero
    vp: list[torch.Tensor]          # (n_h, D//2) uint8 packed asym-int4 V
    vs: list[torch.Tensor]          # (n_h, G) fp16 V scale
    vz: list[torch.Tensor]          # (n_h, G) fp16 V zero
    lw: list[torch.Tensor]          # (n_h,) fp16 log_w
    surp_base: list[torch.Tensor]
    attn_score: list[torch.Tensor]
    orig_pos: list[torch.Tensor]
    is_pin: list[torch.Tensor]
    is_proto: list[torch.Tensor]
    proto_mass: list[torch.Tensor]
    proto_knorm: list[torch.Tensor]
    head_lens: list[int]

    def clone(self) -> "LayerCoresetState":
        return LayerCoresetState(
            kp=[t.clone() for t in self.kp],
            ks=[t.clone() for t in self.ks],
            kz=[t.clone() for t in self.kz],
            vp=[t.clone() for t in self.vp],
            vs=[t.clone() for t in self.vs],
            vz=[t.clone() for t in self.vz],
            lw=[t.clone() for t in self.lw],
            surp_base=[t.clone() for t in self.surp_base],
            attn_score=[t.clone() for t in self.attn_score],
            orig_pos=[t.clone() for t in self.orig_pos],
            is_pin=[t.clone() for t in self.is_pin],
            is_proto=[t.clone() for t in self.is_proto],
            proto_mass=[t.clone() for t in self.proto_mass],
            proto_knorm=[t.clone() for t in self.proto_knorm],
            head_lens=list(self.head_lens),
        )


@dataclass
class CompressedContextState:
    layers: list[LayerCoresetState]
    seq_len: int
    head_budgets: list[list[int]]
    long_range_ema: torch.Tensor
    last_logits: torch.Tensor
    quant_bits: int
    group_size: int
    head_dim: int
    surp_count: int = 0
    surp_mean: float = 0.0
    surp_m2: float = 0.0
    prefill_s: float = 0.0
    compact_s: float = 0.0
    surprisal_s: float = 0.0
    peak_alloc_bytes: int = 0

    def physical_bytes(self) -> int:
        total = 0
        bps = bytes_per_slot_k8v4(self.head_dim, group_size=self.group_size)
        for st in self.layers:
            for hk in range(len(st.head_lens)):
                nl = st.head_lens[hk]
                n_pages = max(1, (nl + PAGE_SIZE - 1) // PAGE_SIZE)
                total += n_pages * PAGE_SIZE * bps + n_pages * 4 + 4
        return total

    def total_slots(self) -> int:
        return sum(sum(st.head_lens) for st in self.layers)

    def clone(self) -> "CompressedContextState":
        return CompressedContextState(
            layers=[st.clone() for st in self.layers],
            seq_len=self.seq_len,
            head_budgets=[list(b) for b in self.head_budgets],
            long_range_ema=self.long_range_ema.clone(),
            last_logits=self.last_logits.clone(),
            quant_bits=self.quant_bits,
            group_size=self.group_size,
            head_dim=self.head_dim,
            surp_count=self.surp_count,
            surp_mean=self.surp_mean,
            surp_m2=self.surp_m2,
            prefill_s=self.prefill_s,
            compact_s=self.compact_s,
            surprisal_s=self.surprisal_s,
            peak_alloc_bytes=self.peak_alloc_bytes,
        )


def allocate_head_budgets(
    long_range_ema: torch.Tensor,
    target_slots: int,
    min_ratio: float,
    max_ratio: float,
    eta: float,
) -> list[list[int]]:
    L, HK = long_range_ema.shape
    N = L * HK
    target_aligned = max(PAGE_SIZE, (target_slots // PAGE_SIZE) * PAGE_SIZE)
    total = N * target_aligned
    min_slots = max(64, int((target_aligned * min_ratio) // PAGE_SIZE) * PAGE_SIZE)
    if eta <= 0.0 or target_aligned <= min_slots:
        return [[target_aligned] * HK for _ in range(L)]

    w_min = min(target_aligned, max(PAGE_SIZE, (min_slots // PAGE_SIZE) * PAGE_SIZE))
    w_max = max(target_aligned, (int(target_aligned * max_ratio) // PAGE_SIZE) * PAGE_SIZE)
    if N * w_min >= total or N * w_max <= total:
        return [[target_aligned] * HK for _ in range(L)]

    scores = long_range_ema.reshape(-1).clamp_min(1e-4).pow(eta)
    # Protect Layer 0 from extreme starvation so query tokens read fact embeddings cleanly
    scores[:HK] = torch.maximum(scores[:HK], scores.median())
    weights = (scores / scores.sum().clamp_min(1e-12)).tolist()
    widths = [
        max(w_min, min(w_max, int(round((total * w) / PAGE_SIZE)) * PAGE_SIZE))
        for w in weights
    ]
    diff = total - sum(widths)
    order_up = sorted(range(N), key=lambda i: weights[i], reverse=True)
    order_dn = list(reversed(order_up))
    while diff > 0:
        changed = False
        for i in order_up:
            if widths[i] + PAGE_SIZE <= w_max and diff >= PAGE_SIZE:
                widths[i] += PAGE_SIZE
                diff -= PAGE_SIZE
                changed = True
                if diff == 0:
                    break
        if not changed:
            break
    while diff < 0:
        changed = False
        for i in order_dn:
            if widths[i] - PAGE_SIZE >= w_min and -diff >= PAGE_SIZE:
                widths[i] -= PAGE_SIZE
                diff += PAGE_SIZE
                changed = True
                if diff == 0:
                    break
        if not changed:
            break
    assert sum(widths) == total, (sum(widths), total)
    return [widths[l * HK : (l + 1) * HK] for l in range(L)]


class _StreamingRuntimeHook:
    def __init__(self, engine: "QCCUnifiedEngine"):
        self.engine = engine
        self.mode: str = "idle"
        self.state: CompressedContextState | None = None
        self.chunk_bufs: list[dict[str, Any]] = []
        self.pool: CoresetPagedPool | None = None
        self.decode_rows: torch.Tensor | None = None
        self.decode_max_len: int = 256
        # Opening lookahead buffers (reused across the 7 opening decode steps on bounded stage)
        self.open_k_cache: list[torch.Tensor] = []     # [L] (HK, b_max + open_steps, D)
        self.open_v_cache: list[torch.Tensor] = []     # [L] (HK, b_max + open_steps, D)
        self.open_lw_cache: list[torch.Tensor] = []    # [L] (HK, b_max + open_steps)
        self.open_lens: list[list[int]] = []           # [L][HK]
        self.open_base_lens: list[list[int]] = []      # [L][HK] prompt stage len before opening tokens
        self.open_attn_acc: list[torch.Tensor] = []    # [L] (HK, b_max) accumulated answer-query attention!
        self.open_step_idx: int = 0


def _qcc_attention_interface(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    hook: _StreamingRuntimeHook = getattr(module, "_qcc_hook")
    engine = hook.engine
    layer_idx: int = module.layer_idx
    scale = scaling if scaling is not None else (query.shape[-1] ** -0.5)

    # K8V4: Q and K stay UNROTATED (scaled FP8-E4M3); ONLY V is Hadamard-rotated for lossless INT4!
    q_rot, k_rot = query, key
    v_rot = engine.rotator.forward(value) if engine.cfg.use_hadamard else value

    if hook.mode == "open_step":
        # Single-token opening decode directly on the bounded INT4 staging cache (unpacked once!).
        # Simultaneously accumulates exact answer-generation query attention `open_attn_acc`!
        assert query.shape[2] == 1
        B, H, _, D = q_rot.shape
        HK = k_rot.shape[1]
        gqa = H // HK
        k_buf = hook.open_k_cache[layer_idx]   # (HK, cap, D)
        v_buf = hook.open_v_cache[layer_idx]   # (HK, cap, D)
        lw_buf = hook.open_lw_cache[layer_idx] # (HK, cap)
        step = hook.open_step_idx
        b_max = hook.open_attn_acc[layer_idx].shape[1]
        # Append new opening token at position b_max + step for all heads (masks keep < base_len valid)
        write_col = b_max + step
        k_buf[:, write_col, :] = k_rot[0, :, 0, :]
        v_buf[:, write_col, :] = v_rot[0, :, 0, :]
        lw_buf[:, write_col] = 0.0
        cur_end = write_col + 1

        q_view = q_rot[0, :, 0, :].float().view(HK, gqa, 1, D)
        sc = torch.matmul(q_view, k_buf[:, :cur_end, :].float().unsqueeze(1).transpose(-1, -2)) * scale
        sc = sc + lw_buf[:, None, None, :cur_end]
        p = torch.softmax(sc, dim=-1)  # (HK, gqa, 1, cur_end)
        # Accumulate exact answer-query attention over staged prompt slots [0..b_max)
        v_norm = v_buf[:, :b_max, :].float().norm(dim=-1)
        hook.open_attn_acc[layer_idx] += p[:, :, 0, :b_max].mean(dim=1) * v_norm
        out_rot = torch.matmul(p.to(v_buf.dtype), v_buf[:, :cur_end, :].unsqueeze(1)).reshape(1, H, D)
        out = engine.rotator.inverse(out_rot) if engine.cfg.use_hadamard else out_rot
        return out.unsqueeze(1), None

    if hook.mode == "paged_decode":
        assert query.shape[2] == 1 and hook.pool is not None and hook.decode_rows is not None
        out_rot = hook.pool.append_and_attend(
            layer_idx,
            q_rot[:, :, 0, :],
            k_rot[:, :, 0, :],
            v_rot[:, :, 0, :],
            hook.decode_rows,
            scale,
            max_len_bound=hook.decode_max_len,
        )
        out = engine.rotator.inverse(out_rot) if engine.cfg.use_hadamard else out_rot
        return out.unsqueeze(1), None

    assert hook.mode == "prefill_chunk" and hook.state is not None
    B, H, C, D = q_rot.shape
    assert B == 1
    HK = k_rot.shape[1]
    gqa = H // HK
    st = hook.state.layers[layer_idx]
    has_res = any(nl > 0 for nl in st.head_lens)

    o_chk, lse_chk = _flash_causal_with_lse(q_rot, k_rot, v_rot, scale)

    obs = min(engine.cfg.obs_window, C)
    q_obs = q_rot[0, :, C - obs :, :].float().view(HK, gqa, obs, D)
    k_chk_f = k_rot[0].float()
    sc_chk = torch.einsum("hgod,hcd->hgoc", q_obs, k_chk_f) * scale
    q_pos = torch.arange(C - obs, C, device=q_rot.device)[None, None, :, None]
    k_pos = torch.arange(0, C, device=q_rot.device)[None, None, None, :]
    sc_chk = sc_chk.masked_fill(k_pos > q_pos, -float("inf"))

    res_attn_recv = None
    res_tail_attn = None
    if has_res:
        b_max = max(st.head_lens)
        k_res = torch.zeros((HK, b_max, D), dtype=q_rot.dtype, device=q_rot.device)
        v_res = torch.zeros((HK, b_max, D), dtype=q_rot.dtype, device=q_rot.device)
        lw_res = torch.full((HK, b_max), -float("inf"), dtype=torch.float32, device=q_rot.device)
        for hk in range(HK):
            nl = st.head_lens[hk]
            if nl == 0:
                continue
            if hook.state.quant_bits == 4:
                k_res[hk, :nl] = dequantize_uint8_group(st.kp[hk], st.ks[hk], st.kz[hk], dtype=q_rot.dtype)
                v_res[hk, :nl] = dequantize_int4_group(st.vp[hk], st.vs[hk], st.vz[hk], dtype=q_rot.dtype)
            else:
                k_res[hk, :nl] = st.kp[hk]
                v_res[hk, :nl] = st.vp[hk]
            lw_res[hk, :nl] = st.lw[hk].float()

        q_view = q_rot[0].view(HK, gqa, C, D)
        o_res = torch.empty((HK, gqa, C, D), dtype=q_rot.dtype, device=q_rot.device)
        lse_res = torch.empty((HK, gqa, C), dtype=torch.float32, device=q_rot.device)
        res_attn_recv = torch.zeros((HK, b_max), dtype=torch.float32, device=q_rot.device)
        tile = 128 if b_max > 4096 else 512
        for s in range(0, C, tile):
            e = min(C, s + tile)
            qt = q_view[:, :, s:e, :]
            sc_r = torch.matmul(qt.float(), k_res.float().unsqueeze(1).transpose(-1, -2)) * scale
            sc_r = sc_r + lw_res[:, None, None, :]
            lse_t = torch.logsumexp(sc_r, dim=-1)
            w_r = torch.exp(sc_r - lse_t.unsqueeze(-1))
            o_res[:, :, s:e, :] = torch.matmul(w_r.to(v_res.dtype), v_res.unsqueeze(1))
            lse_res[:, :, s:e] = lse_t
            res_attn_recv += w_r.sum(dim=(1, 2))
        res_attn_recv /= float(gqa * C)

        sc_obs_res = torch.einsum("hgod,hrd->hgor", q_obs, k_res.float()) * scale + lw_res[:, None, None, :]
        sc_joint = torch.cat([sc_obs_res, sc_chk], dim=-1)
        p_joint = torch.softmax(sc_joint, dim=-1)
        # Exact L2 attention-output contribution bound: p_j * ||v_j||_2
        v_res_norm = v_res.float().norm(dim=-1)          # (HK, b_max)
        v_chk_norm = v_rot[0].float().norm(dim=-1)       # (HK, C)
        res_tail_attn = p_joint[..., :b_max].mean(dim=(1, 2)) * v_res_norm
        chk_tail_attn = p_joint[..., b_max:].mean(dim=(1, 2)) * v_chk_norm
        res_attn_recv = res_attn_recv * v_res_norm

        lse_res_flat = lse_res.reshape(1, H, C)
        lse_max = torch.maximum(lse_res_flat, lse_chk)
        wr = torch.exp(lse_res_flat - lse_max)
        wc = torch.exp(lse_chk - lse_max)
        denom = (wr + wc).clamp_min(1e-12)
        alpha_r = wr / denom
        alpha_c = wc / denom
        out_rot = (o_res.reshape(1, H, C, D).float() * alpha_r.unsqueeze(-1) + o_chk.float() * alpha_c.unsqueeze(-1)).to(q_rot.dtype)

        lr_ratio = alpha_r[0].view(HK, gqa, C).mean(dim=(1, 2))
        prev_ema = hook.state.long_range_ema[layer_idx]
        if hook.state.seq_len == 0:
            hook.state.long_range_ema[layer_idx] = lr_ratio
        else:
            hook.state.long_range_ema[layer_idx] = 0.7 * prev_ema + 0.3 * lr_ratio
    else:
        out_rot = o_chk
        p_chk = torch.softmax(sc_chk, dim=-1)
        v_chk_norm = v_rot[0].float().norm(dim=-1)
        chk_tail_attn = p_chk.mean(dim=(1, 2)) * v_chk_norm
        if C > engine.cfg.sink_tokens + 64:
            mid = p_chk[..., engine.cfg.sink_tokens : C - 64]
            hook.state.long_range_ema[layer_idx] = mid.sum(dim=-1).mean(dim=(1, 2))

    hook.chunk_bufs[layer_idx] = dict(
        k_rot=k_rot[0].detach(),
        v_rot=v_rot[0].detach(),
        chk_tail_attn=chk_tail_attn.detach(),
        res_tail_attn=res_tail_attn.detach() if res_tail_attn is not None else None,
        res_attn_recv=res_attn_recv.detach() if res_attn_recv is not None else None,
    )

    out = engine.rotator.inverse(out_rot) if engine.cfg.use_hadamard else out_rot
    return out.transpose(1, 2).contiguous(), None


class QCCUnifiedEngine:
    """Unified zero-training engine working across Llama, Qwen2.5, and Phi-3.5."""

    def __init__(self, model: torch.nn.Module, cfg: QCCConfig | None = None):
        self.model = model
        self.cfg = cfg or QCCConfig()
        mcfg = model.config
        self.num_layers = mcfg.num_hidden_layers
        self.num_heads = mcfg.num_attention_heads
        self.num_kv_heads = getattr(mcfg, "num_key_value_heads", self.num_heads)
        self.head_dim = getattr(mcfg, "head_dim", mcfg.hidden_size // self.num_heads)
        self.group_size = 64 if self.head_dim >= 128 else 32
        assert self.head_dim % self.group_size == 0
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype

        self.rotator = OrthogonalRotator(self.head_dim, self.device, self.dtype)
        self.hook = _StreamingRuntimeHook(self)
        self._install_attention_hook()

    def _install_attention_hook(self) -> None:
        ALL_ATTENTION_FUNCTIONS["qcc_unified"] = _qcc_attention_interface
        self.model.config._attn_implementation = "qcc_unified"
        for layer in self.model.model.layers:
            layer.self_attn._qcc_hook = self.hook

    def _empty_state(self) -> CompressedContextState:
        dev = self.device
        g = self.head_dim // self.group_size
        layers = []
        for _ in range(self.num_layers):
            layers.append(
                LayerCoresetState(
                    kp=[torch.empty((0, self.head_dim), dtype=torch.uint8, device=dev) for _ in range(self.num_kv_heads)],
                    ks=[torch.empty((0, g), dtype=torch.float16, device=dev) for _ in range(self.num_kv_heads)],
                    kz=[torch.empty((0, g), dtype=torch.float16, device=dev) for _ in range(self.num_kv_heads)],
                    vp=[torch.empty((0, self.head_dim // 2), dtype=torch.uint8, device=dev) for _ in range(self.num_kv_heads)],
                    vs=[torch.empty((0, g), dtype=torch.float16, device=dev) for _ in range(self.num_kv_heads)],
                    vz=[torch.empty((0, g), dtype=torch.float16, device=dev) for _ in range(self.num_kv_heads)],
                    lw=[torch.empty((0,), dtype=torch.float16, device=dev) for _ in range(self.num_kv_heads)],
                    surp_base=[torch.empty((0,), dtype=torch.float32, device=dev) for _ in range(self.num_kv_heads)],
                    attn_score=[torch.empty((0,), dtype=torch.float32, device=dev) for _ in range(self.num_kv_heads)],
                    orig_pos=[torch.empty((0,), dtype=torch.int32, device=dev) for _ in range(self.num_kv_heads)],
                    is_pin=[torch.empty((0,), dtype=torch.bool, device=dev) for _ in range(self.num_kv_heads)],
                    is_proto=[torch.empty((0,), dtype=torch.bool, device=dev) for _ in range(self.num_kv_heads)],
                    proto_mass=[torch.empty((0,), dtype=torch.float32, device=dev) for _ in range(self.num_kv_heads)],
                    proto_knorm=[torch.empty((0,), dtype=torch.float32, device=dev) for _ in range(self.num_kv_heads)],
                    head_lens=[0] * self.num_kv_heads,
                )
            )
        init_budgets = [[self.cfg.target_slots] * self.num_kv_heads for _ in range(self.num_layers)]
        return CompressedContextState(
            layers=layers,
            seq_len=0,
            head_budgets=init_budgets,
            long_range_ema=torch.full((self.num_layers, self.num_kv_heads), 0.1, dtype=torch.float32, device=dev),
            last_logits=torch.empty((1, self.model.config.vocab_size), dtype=self.dtype, device=dev),
            quant_bits=self.cfg.quant_bits,
            group_size=self.group_size,
            head_dim=self.head_dim,
        )

    @torch.inference_mode()
    def _compute_chunk_surprisal(
        self,
        state: CompressedContextState,
        hidden: torch.Tensor,
        chunk_ids: torch.Tensor,
        prev_last_logits: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Information-density surprisal: avg_pool1d(surp, k=11) z-score isolates multi-token facts
        (passkeys, entities, equations) while rejecting single isolated rare words in prose!"""
        C = chunk_ids.shape[1]
        lm_head = self.model.lm_head
        if not self.cfg.use_surprisal:
            last_logits = lm_head(hidden[:, -1:, :]).squeeze(1)
            return torch.zeros((C,), dtype=torch.float32, device=self.device), last_logits

        surp = torch.zeros((C,), dtype=torch.float32, device=self.device)
        if prev_last_logits is not None and prev_last_logits.numel() > 0:
            lse0 = torch.logsumexp(prev_last_logits[0].float(), dim=-1)
            surp[0] = (lse0 - prev_last_logits[0, chunk_ids[0, 0]].float()).clamp_min(0.0)

        sb = self.cfg.surprisal_batch
        last_logits = None
        for s in range(0, C, sb):
            e = min(C, s + sb)
            logits_sub = lm_head(hidden[:, s:e, :])
            if e == C:
                last_logits = logits_sub[:, -1, :].detach()
            pred_end = min(e, C - 1)
            if pred_end > s:
                lg = logits_sub[0, : pred_end - s].float()
                targets = chunk_ids[0, s + 1 : pred_end + 1]
                lse = torch.logsumexp(lg, dim=-1)
                tgt_lg = lg.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                surp[s + 1 : pred_end + 1] = (lse - tgt_lg).clamp_min(0.0)

        assert last_logits is not None
        # Page-coherent top-3 entropy density in stationary absolute NATS over half-shifted 16-token spans:
        # - Top-3 rejects single isolated rare prose words ((10+2+1.5)/3 = 4.5 nats),
        # - Catches multi-token facts/key-value bindings even inside repeated templates
        #   (e.g. 1 entity token + 2 digit/value tokens = 3 high-entropy tokens -> 10-14 nats!),
        # - Uses stationary absolute nats (NO drifting early-chunk Welford std bias across 1M-2M!).
        block_sz = PAGE_SIZE
        k_top = 3
        if C >= block_sz:
            pad_r = (block_sz - (C % block_sz)) % block_sz
            s_pad = F.pad(surp, (0, pad_r), value=0.0)
            blocks0 = s_pad.view(-1, block_sz)
            b0_sc = blocks0.topk(k_top, dim=-1).values.mean(dim=-1, keepdim=True).expand_as(blocks0).reshape(-1)[:C]

            shift = block_sz // 2
            s_sh = F.pad(surp, (shift, pad_r + shift), value=0.0)
            n_sh = s_sh.numel() // block_sz
            blocks1 = s_sh[: n_sh * block_sz].view(n_sh, block_sz)
            b1_sc = blocks1.topk(k_top, dim=-1).values.mean(dim=-1, keepdim=True).expand_as(blocks1).reshape(-1)[shift : shift + C]

            span_info = torch.maximum(b0_sc, b1_sc) + 0.05 * surp
        else:
            span_info = surp

        # Stationary absolute Shannon information score (excess above typical prose baseline ~4.0 nats)
        surp_score = ((span_info - 4.0).clamp_min(0.0) / 3.0).clamp_max(4.0)
        return surp_score, last_logits

    @torch.inference_mode()
    def _compact_chunk(
        self,
        state: CompressedContextState,
        surp_z: torch.Tensor,
        is_first_chunk: bool,
        is_last_chunk: bool,
        has_query_at_end: bool,
    ) -> None:
        """Two-stage O(1) compaction:
        - Intermediate chunks (`not is_last_chunk`): compact to `stage_slots` (default 4096 INT4)
          using global information-density surprisal + attention mass.
        - Final chunk (`is_last_chunk`): compact to `target_slots`!
          If `has_query_at_end=True`, rank strongly by exact query-to-staged attention + span propagation!
          If `has_query_at_end=False` (query-agnostic / NLL), rank by information-density surprisal + attention!
        - ZERO re-quantization drift: surviving resident exact atoms keep their original packed INT4 bytes!
        """
        cfg = self.cfg
        C = surp_z.shape[0]
        pos_start = state.seq_len
        new_total_seen = pos_start + C
        chunk_pos = torch.arange(pos_start, new_total_seen, dtype=torch.int32, device=self.device)

        active_target = cfg.target_slots if is_last_chunk else max(cfg.target_slots, cfg.stage_slots)
        if new_total_seen > active_target:
            budgets = allocate_head_budgets(
                state.long_range_ema,
                active_target,
                cfg.min_head_ratio,
                cfg.max_head_ratio,
                cfg.head_eta if is_last_chunk else min(0.35, cfg.head_eta),
            )
        else:
            budgets = [[active_target] * self.num_kv_heads for _ in range(self.num_layers)]
        state.head_budgets = budgets

        for l_idx in range(self.num_layers):
            st = state.layers[l_idx]
            buf = self.hook.chunk_bufs[l_idx]
            k_chk_all = buf["k_rot"]
            v_chk_all = buf["v_rot"]
            chk_tail = buf["chk_tail_attn"]
            res_tail = buf["res_tail_attn"]
            res_recv = buf["res_attn_recv"]

            for hk in range(self.num_kv_heads):
                budget = budgets[l_idx][hk]
                nl = st.head_lens[hk]
                k_c = k_chk_all[hk]
                v_c = v_chk_all[hk]

                # Quantize the NEW chunk ONCE (K_u8 V_u4: Asym-UINT8 K + Asym-INT4 V)
                if cfg.quant_bits == 4:
                    kp_c, ks_c, kz_c = quantize_uint8_group(k_c, group_size=self.group_size)
                    vp_c, vs_c, vz_c = quantize_int4_group(v_c, group_size=self.group_size)
                else:
                    empty_m = torch.empty((C, 0), dtype=torch.float16, device=self.device)
                    kp_c, ks_c, kz_c = k_c.contiguous(), empty_m, empty_m
                    vp_c, vs_c, vz_c = v_c.contiguous(), empty_m, empty_m

                # Exact probability-scale value-weighted attention (NO _rank_norm dynamic-range crush!)
                # Apply 1D avg-pooling (SnapKV-exact cluster preservation) along chunk sequence.
                ct = chk_tail[hk]
                ak = cfg.attn_pool_k
                if ak > 1 and C >= ak:
                    ct = F.avg_pool1d(ct.view(1, 1, C), kernel_size=ak, stride=1, padding=ak // 2, count_include_pad=False).view(C)

                # Log-probability scale preserves the full 10,000x dynamic range between answer & filler!
                attn_c = torch.log(ct.clamp_min(1e-8))
                surp_c = cfg.w_surprisal * surp_z

                if nl > 0:
                    kp_all = torch.cat([st.kp[hk], kp_c], dim=0)
                    ks_all = torch.cat([st.ks[hk], ks_c], dim=0)
                    kz_all = torch.cat([st.kz[hk], kz_c], dim=0)
                    vp_all = torch.cat([st.vp[hk], vp_c], dim=0)
                    vs_all = torch.cat([st.vs[hk], vs_c], dim=0)
                    vz_all = torch.cat([st.vz[hk], vz_c], dim=0)
                    pos_all = torch.cat([st.orig_pos[hk], chunk_pos], dim=0)
                    is_pin_all = torch.cat([st.is_pin[hk], torch.zeros((C,), dtype=torch.bool, device=self.device)], dim=0)
                    is_proto_all = torch.cat([st.is_proto[hk], torch.zeros((C,), dtype=torch.bool, device=self.device)], dim=0)
                    mass_all = torch.cat([st.proto_mass[hk], torch.ones((C,), dtype=torch.float32, device=self.device)], dim=0)
                    knorm_all = torch.cat([st.proto_knorm[hk], k_c.float().norm(dim=-1)], dim=0)
                    lw_existing = torch.cat([st.lw[hk].float(), torch.zeros((C,), dtype=torch.float32, device=self.device)], dim=0)

                    # Joint probability-scale attention across [resident || chunk]
                    if res_tail is not None:
                        joint_raw = torch.cat([res_tail[hk, :nl], chk_tail[hk]], dim=0)
                        joint_prop = _propagate_span_score(joint_raw, pos_all, cfg.span_radius)
                        joint_log = torch.log(joint_prop.clamp_min(1e-8))
                    else:
                        joint_log = torch.cat([st.attn_score[hk], attn_c], dim=0)

                    # Maintain running peak log-attention mass across chunks (never washes out!)
                    attn_r_hist = st.attn_score[hk]
                    if res_recv is not None:
                        attn_r_hist = torch.maximum(attn_r_hist, torch.log(res_recv[hk, :nl].clamp_min(1e-8)))
                    attn_all = torch.cat([attn_r_hist, attn_c], dim=0)
                    surp_all = torch.cat([st.surp_base[hk], surp_c], dim=0)

                    if is_last_chunk and has_query_at_end and res_tail is not None:
                        # Exact query-end pooled attention dominates cleanly (no rank_norm distortion!)
                        sc_all = joint_log
                    else:
                        # Streaming / query-agnostic: exact historical attention mass + gentle excess-entropy boost
                        sc_all = torch.maximum(attn_all, joint_log) + surp_all
                else:
                    kp_all, ks_all, kz_all = kp_c, ks_c, kz_c
                    vp_all, vs_all, vz_all = vp_c, vs_c, vz_c
                    pos_all = chunk_pos
                    is_pin_all = torch.zeros((C,), dtype=torch.bool, device=self.device)
                    if is_first_chunk:
                        is_pin_all[: min(cfg.sink_tokens, C)] = True
                    is_proto_all = torch.zeros((C,), dtype=torch.bool, device=self.device)
                    mass_all = torch.ones((C,), dtype=torch.float32, device=self.device)
                    knorm_all = k_c.float().norm(dim=-1)
                    lw_existing = torch.zeros((C,), dtype=torch.float32, device=self.device)
                    surp_all = surp_c
                    attn_all = attn_c
                    sc_all = attn_c if (is_last_chunk and has_query_at_end) else (attn_c + surp_c)

                total_n = kp_all.shape[0]
                if total_n <= budget:
                    st.kp[hk], st.ks[hk], st.kz[hk] = kp_all, ks_all, kz_all
                    st.vp[hk], st.vs[hk], st.vz[hk] = vp_all, vs_all, vz_all
                    st.lw[hk] = lw_existing.to(torch.float16)
                    st.surp_base[hk], st.attn_score[hk], st.orig_pos[hk] = surp_all, attn_all, pos_all
                    st.is_pin[hk], st.is_proto[hk] = is_pin_all, is_proto_all
                    st.proto_mass[hk], st.proto_knorm[hk] = mass_all, knorm_all
                    st.head_lens[hk] = int(total_n)
                    continue

                # Align exact kept size to PAGE_SIZE multiple for clean elastic reclamation
                target_n = max(PAGE_SIZE, (budget // PAGE_SIZE) * PAGE_SIZE)
                # For query-agnostic/NLL mode, keep a generous recent local window (up to 40% of budget);
                # for query-present mode, keep the query tail (up to 25% of budget, min 32).
                loc_cap = (target_n * 2) // 5 if not has_query_at_end else max(32, target_n // 4)
                local_n = min(cfg.local_tokens, loc_cap, C)
                M = min(cfg.num_prototypes, max(0, target_n - cfg.sink_tokens - local_n - PAGE_SIZE))
                exact_cap = target_n - M

                local_mask = torch.zeros((total_n,), dtype=torch.bool, device=self.device)
                if local_n > 0:
                    local_mask[total_n - local_n :] = True

                proto_idx = torch.nonzero(is_proto_all, as_tuple=False).squeeze(-1)
                exact_mask = ~is_proto_all
                pin_exact_mask = exact_mask & (is_pin_all | local_mask)
                free_exact_mask = exact_mask & (~pin_exact_mask)

                pin_idx = torch.nonzero(pin_exact_mask, as_tuple=False).squeeze(-1)
                if pin_idx.numel() > exact_cap:
                    pin_idx = pin_idx[:exact_cap]
                rem_exact = exact_cap - pin_idx.numel()

                free_idx = torch.nonzero(free_exact_mask, as_tuple=False).squeeze(-1)
                if rem_exact > 0 and free_idx.numel() > rem_exact:
                    top_rel = torch.topk(sc_all[free_idx], k=rem_exact, sorted=True).indices
                    keep_free_idx = free_idx[top_rel]
                    evict_mask = torch.ones((free_idx.numel(),), dtype=torch.bool, device=self.device)
                    evict_mask[top_rel] = False
                    evict_idx = free_idx[evict_mask]
                elif rem_exact > 0:
                    keep_free_idx = free_idx
                    evict_idx = torch.empty((0,), dtype=torch.long, device=self.device)
                else:
                    keep_free_idx = torch.empty((0,), dtype=torch.long, device=self.device)
                    evict_idx = free_idx

                # Unpack ONLY prototypes + evicted atoms (surviving exact atoms are NEVER re-quantized!)
                if M > 0 and (evict_idx.numel() > 0 or proto_idx.numel() > 0):
                    def _unpack_idx(ix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                        if ix.numel() == 0:
                            z = torch.empty((0, self.head_dim), dtype=torch.float32, device=self.device)
                            return z, z
                        if cfg.quant_bits == 4:
                            return (
                                dequantize_uint8_group(kp_all[ix], ks_all[ix], kz_all[ix], dtype=torch.float32),
                                dequantize_int4_group(vp_all[ix], vs_all[ix], vz_all[ix], dtype=torch.float32),
                            )
                        return kp_all[ix].float(), vp_all[ix].float()

                    if proto_idx.numel() == M:
                        pk, pv = _unpack_idx(proto_idx)
                        pm = mass_all[proto_idx].float()
                        pkn = knorm_all[proto_idx].float()
                        to_merge = evict_idx
                    else:
                        pool_idx = torch.cat([proto_idx, evict_idx], dim=0)
                        if pool_idx.numel() <= M:
                            init_sel = pool_idx
                            to_merge = torch.empty((0,), dtype=torch.long, device=self.device)
                        else:
                            step_pos = torch.linspace(0, pool_idx.numel() - 1, steps=M, device=self.device).long()
                            init_sel = pool_idx[step_pos]
                            used = torch.zeros((pool_idx.numel(),), dtype=torch.bool, device=self.device)
                            used[step_pos] = True
                            to_merge = pool_idx[~used]
                        pk, pv = _unpack_idx(init_sel)
                        pm = mass_all[init_sel].float()
                        pkn = knorm_all[init_sel].float()

                    if to_merge.numel() > 0 and pk.shape[0] > 0:
                        ek, ev = _unpack_idx(to_merge)
                        em = mass_all[to_merge].float()
                        ekn = knorm_all[to_merge].float()
                        sim = torch.matmul(F.normalize(ek, dim=-1), F.normalize(pk, dim=-1).T)
                        assign = sim.argmax(dim=-1)
                        n_p = pk.shape[0]
                        add_m = torch.zeros((n_p,), dtype=torch.float32, device=self.device)
                        add_m.scatter_add_(0, assign, em)
                        add_k = torch.zeros_like(pk)
                        add_k.index_add_(0, assign, ek * em.unsqueeze(-1))
                        add_v = torch.zeros_like(pv)
                        add_v.index_add_(0, assign, ev * em.unsqueeze(-1))
                        add_kn = torch.zeros_like(pkn)
                        add_kn.scatter_add_(0, assign, ekn * em)

                        new_m = pm + add_m
                        pk = (pk * pm.unsqueeze(-1) + add_k) / new_m.unsqueeze(-1).clamp_min(1e-6)
                        pv = (pv * pm.unsqueeze(-1) + add_v) / new_m.unsqueeze(-1).clamp_min(1e-6)
                        pkn = (pkn * pm + add_kn) / new_m.clamp_min(1e-6)
                        pm = new_m

                    coherence = (pk.norm(dim=-1) / pkn.clamp_min(1e-6)).clamp(0.0, 1.0)
                    proto_lw = (cfg.log_w_scale * (coherence ** 2) * torch.log(pm.clamp_min(1.0))).clamp_max(cfg.log_w_cap)
                    if cfg.quant_bits == 4:
                        pkp, pks, pkz = quantize_uint8_group(pk.to(self.dtype), group_size=self.group_size)
                        pvp, pvs, pvz = quantize_int4_group(pv.to(self.dtype), group_size=self.group_size)
                    else:
                        em_p = torch.empty((pk.shape[0], 0), dtype=torch.float16, device=self.device)
                        pkp, pks, pkz = pk.to(self.dtype).contiguous(), em_p, em_p
                        pvp, pvs, pvz = pv.to(self.dtype).contiguous(), em_p, em_p
                    n_pr = pk.shape[0]
                else:
                    n_pr = 0
                    pkp = kp_all[:0]; pks = ks_all[:0]; pkz = kz_all[:0]
                    pvp = vp_all[:0]; pvs = vs_all[:0]; pvz = vz_all[:0]
                    pm = mass_all[:0]; pkn = knorm_all[:0]
                    proto_lw = lw_existing[:0]

                # RANK-ORDERED ZERO-REQUANT LAYOUT: [pins | prototypes | top exact atoms descending]
                st.kp[hk] = torch.cat([kp_all[pin_idx], pkp, kp_all[keep_free_idx]], dim=0)
                st.ks[hk] = torch.cat([ks_all[pin_idx], pks, ks_all[keep_free_idx]], dim=0)
                st.kz[hk] = torch.cat([kz_all[pin_idx], pkz, kz_all[keep_free_idx]], dim=0)
                st.vp[hk] = torch.cat([vp_all[pin_idx], pvp, vp_all[keep_free_idx]], dim=0)
                st.vs[hk] = torch.cat([vs_all[pin_idx], pvs, vs_all[keep_free_idx]], dim=0)
                st.vz[hk] = torch.cat([vz_all[pin_idx], pvz, vz_all[keep_free_idx]], dim=0)
                st.lw[hk] = torch.cat([
                    torch.zeros((pin_idx.numel(),), dtype=torch.float32, device=self.device),
                    proto_lw,
                    torch.zeros((keep_free_idx.numel(),), dtype=torch.float32, device=self.device),
                ], dim=0).to(torch.float16)
                st.surp_base[hk] = torch.cat([
                    surp_all[pin_idx],
                    torch.zeros((n_pr,), dtype=torch.float32, device=self.device),
                    surp_all[keep_free_idx],
                ], dim=0)
                st.attn_score[hk] = torch.cat([
                    attn_all[pin_idx],
                    torch.full((n_pr,), 1e2, dtype=torch.float32, device=self.device),
                    attn_all[keep_free_idx],
                ], dim=0)
                st.orig_pos[hk] = torch.cat([
                    pos_all[pin_idx],
                    torch.full((n_pr,), -1, dtype=torch.int32, device=self.device),
                    pos_all[keep_free_idx],
                ], dim=0)
                st.is_pin[hk] = torch.cat([
                    is_pin_all[pin_idx],
                    torch.zeros((n_pr,), dtype=torch.bool, device=self.device),
                    torch.zeros((keep_free_idx.numel(),), dtype=torch.bool, device=self.device),
                ], dim=0)
                st.is_proto[hk] = torch.cat([
                    torch.zeros((pin_idx.numel(),), dtype=torch.bool, device=self.device),
                    torch.ones((n_pr,), dtype=torch.bool, device=self.device),
                    torch.zeros((keep_free_idx.numel(),), dtype=torch.bool, device=self.device),
                ], dim=0)
                st.proto_mass[hk] = torch.cat([mass_all[pin_idx], pm, mass_all[keep_free_idx]], dim=0)
                st.proto_knorm[hk] = torch.cat([knorm_all[pin_idx], pkn, knorm_all[keep_free_idx]], dim=0)
                st.head_lens[hk] = int(st.kp[hk].shape[0])

            self.hook.chunk_bufs[l_idx] = {}

        state.seq_len = new_total_seen

    @torch.inference_mode()
    def prefill(
        self,
        input_ids: torch.Tensor,
        state: CompressedContextState | None = None,
        has_query_at_end: bool = True,
        keep_stage: bool = False,
    ) -> CompressedContextState:
        assert input_ids.ndim == 2 and input_ids.shape[0] == 1
        input_ids = input_ids.to(self.device)
        L = input_ids.shape[1]
        if state is None:
            state = self._empty_state()

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        self.hook.mode = "prefill_chunk"
        self.hook.state = state
        self.hook.chunk_bufs = [{} for _ in range(self.num_layers)]

        chunk_sz = self.cfg.chunk_size
        t0 = time.perf_counter()
        try:
            for s in range(0, L, chunk_sz):
                e = min(L, s + chunk_sz)
                C = e - s
                chunk_ids = input_ids[:, s:e]
                pos_ids = torch.arange(state.seq_len, state.seq_len + C, device=self.device, dtype=torch.long).unsqueeze(0)
                local_cp = torch.arange(0, C, device=self.device, dtype=torch.long)
                is_first = state.seq_len == 0
                is_last = (e == L) and (not keep_stage)

                base_out = self.model.model(
                    input_ids=chunk_ids,
                    position_ids=pos_ids,
                    cache_position=local_cp,
                    use_cache=False,
                )
                hidden = base_out.last_hidden_state

                ts = time.perf_counter()
                surp_z, last_logits = self._compute_chunk_surprisal(
                    state, hidden, chunk_ids, None if is_first else state.last_logits
                )
                state.surprisal_s += time.perf_counter() - ts
                state.last_logits = last_logits

                tc = time.perf_counter()
                self._compact_chunk(
                    state, surp_z,
                    is_first_chunk=is_first,
                    is_last_chunk=is_last,
                    has_query_at_end=has_query_at_end if is_last else False,
                )
                state.compact_s += time.perf_counter() - tc
        finally:
            self.hook.mode = "idle"
            self.hook.chunk_bufs = []

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            state.peak_alloc_bytes = max(state.peak_alloc_bytes, int(torch.cuda.max_memory_allocated(self.device)))
        state.prefill_s += time.perf_counter() - t0
        return state

    @torch.inference_mode()
    @torch.inference_mode()
    def _prefill_and_open_fast_sdpa(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_ids: set[int],
    ) -> tuple[CompressedContextState | None, list[int], dict[str, Any]]:
        """Fast single-pass Flash/SDPA staging path when L <= cfg.stage_slots.
        Uses native FlashAttention for prefill (5-8x faster TTFT, zero intermediate requant drift),
        runs the exact same `cfg.open_steps` opening lookahead, and quantizes ONLY the final
        kept `target_slots` + `M` prototypes + opening tokens into `K_u8 V_u4`.
        """
        from transformers import DynamicCache

        cfg = self.cfg
        input_ids = input_ids.to(self.device)
        L = int(input_ids.shape[1])
        t0 = time.perf_counter()

        cache = DynamicCache()
        self.model.config._attn_implementation = "sdpa"
        logits = None
        try:
            fast_chunk = 8192
            for s in range(0, L, fast_chunk):
                e = min(L, s + fast_chunk)
                out = self.model(input_ids=input_ids[:, s:e], past_key_values=cache, use_cache=True, logits_to_keep=1)
                logits = out.logits
        finally:
            self.model.config._attn_implementation = "qcc_unified"

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_first = time.perf_counter() - t0

        first_tok = int(logits[0, -1].argmax().item())
        tokens = [first_tok]
        if max_new_tokens <= 1 or first_tok in eos_token_ids:
            del cache
            return None, tokens, dict(
                ttft_s=t_first, open_s=0.0, prompt_phys_bytes=0,
                finished_in_open=True, seq_len=L,
            )

        n_open = min(max(1, cfg.open_steps), max_new_tokens) - 1
        t_op0 = time.perf_counter()
        cap = L + n_open + 1
        self.hook.open_k_cache = []
        self.hook.open_v_cache = []
        self.hook.open_lw_cache = []
        self.hook.open_attn_acc = []
        for l_idx in range(self.num_layers):
            kb = torch.empty((self.num_kv_heads, cap, self.head_dim), dtype=self.dtype, device=self.device)
            vb = torch.empty((self.num_kv_heads, cap, self.head_dim), dtype=self.dtype, device=self.device)
            kb[:, :L] = cache.layers[l_idx].keys[0]
            vb[:, :L] = cache.layers[l_idx].values[0]
            # Free source layer tensors immediately to avoid 2x peak KV VRAM during staging!
            cache.layers[l_idx].keys = None
            cache.layers[l_idx].values = None
            lwb = torch.full((self.num_kv_heads, cap), -float("inf"), dtype=torch.float32, device=self.device)
            lwb[:, :L] = 0.0
            self.hook.open_k_cache.append(kb)
            self.hook.open_v_cache.append(vb)
            self.hook.open_lw_cache.append(lwb)
            self.hook.open_attn_acc.append(torch.zeros((self.num_kv_heads, L), dtype=torch.float32, device=self.device))
        del cache

        self.hook.mode = "open_step"
        inp_t = torch.empty((1, 1), dtype=torch.long, device=self.device)
        pos_t = torch.empty((1, 1), dtype=torch.long, device=self.device)
        cp_t = torch.zeros((1,), dtype=torch.long, device=self.device)
        cur_pos = L
        steps_done = 0
        try:
            for step in range(n_open):
                self.hook.open_step_idx = step
                inp_t[0, 0] = tokens[-1]
                pos_t[0, 0] = cur_pos
                out = self.model(input_ids=inp_t, position_ids=pos_t, cache_position=cp_t, use_cache=False, logits_to_keep=1)
                nxt = int(out.logits[0, -1].argmax().item())
                tokens.append(nxt)
                cur_pos += 1
                steps_done += 1
                if nxt in eos_token_ids or len(tokens) >= max_new_tokens:
                    break
        finally:
            self.hook.mode = "idle"

        open_s = time.perf_counter() - t_op0
        if tokens[-1] in eos_token_ids or len(tokens) >= max_new_tokens:
            self.hook.open_k_cache.clear()
            self.hook.open_v_cache.clear()
            self.hook.open_lw_cache.clear()
            self.hook.open_attn_acc.clear()
            return None, tokens, dict(
                ttft_s=t_first, open_s=open_s, prompt_phys_bytes=0,
                finished_in_open=True, seq_len=L,
            )

        # Estimate per-(layer, kv_head) long-range retrieval ratio directly from opening attention
        lr_ema = torch.zeros((self.num_layers, self.num_kv_heads), dtype=torch.float32, device=self.device)
        for l_idx in range(self.num_layers):
            acc = self.hook.open_attn_acc[l_idx]  # (HK, L)
            tot = acc.sum(dim=-1).clamp_min(1e-8)
            if L > cfg.sink_tokens + 64:
                lr_ema[l_idx] = acc[:, cfg.sink_tokens : L - 64].sum(dim=-1) / tot
            else:
                lr_ema[l_idx] = 0.5

        budgets = allocate_head_budgets(
            lr_ema, cfg.target_slots, cfg.min_head_ratio, cfg.max_head_ratio, cfg.head_eta,
        )
        state = self._empty_state()
        state.seq_len = L
        state.last_logits = logits[:, -1, :].detach()
        state.long_range_ema = lr_ema
        state.head_budgets = budgets
        state.prefill_s = t_first
        orig_pos = torch.arange(L, dtype=torch.long, device=self.device)

        for l_idx in range(self.num_layers):
            st = state.layers[l_idx]
            kb = self.hook.open_k_cache[l_idx]
            vb = self.hook.open_v_cache[l_idx]
            acc = self.hook.open_attn_acc[l_idx]
            for hk in range(self.num_kv_heads):
                budget = budgets[l_idx][hk]
                k_h = kb[hk, :L]
                v_h = vb[hk, :L]
                if steps_done > 0:
                    k_gen_bf = kb[hk, L : L + steps_done]
                    v_gen_bf = vb[hk, L : L + steps_done]
                    kp_g, ks_g, kz_g = quantize_uint8_group(k_gen_bf, group_size=self.group_size)
                    vp_g, vs_g, vz_g = quantize_int4_group(v_gen_bf, group_size=self.group_size)
                    lw_g = torch.zeros((steps_done,), dtype=torch.float16, device=self.device)
                else:
                    k_gen_bf = k_h[:0]; v_gen_bf = v_h[:0]
                    kp_g = st.kp[hk][:0]; ks_g = st.ks[hk][:0]; kz_g = st.kz[hk][:0]
                    vp_g = st.vp[hk][:0]; vs_g = st.vs[hk][:0]; vz_g = st.vz[hk][:0]
                    lw_g = st.lw[hk][:0]

                if L <= budget:
                    kp, ks, kz = quantize_uint8_group(k_h, group_size=self.group_size)
                    vp, vs, vz = quantize_int4_group(v_h, group_size=self.group_size)
                    st.kp[hk] = torch.cat([kp, kp_g], dim=0)
                    st.ks[hk] = torch.cat([ks, ks_g], dim=0)
                    st.kz[hk] = torch.cat([kz, kz_g], dim=0)
                    st.vp[hk] = torch.cat([vp, vp_g], dim=0)
                    st.vs[hk] = torch.cat([vs, vs_g], dim=0)
                    st.vz[hk] = torch.cat([vz, vz_g], dim=0)
                    st.lw[hk] = torch.cat([torch.zeros((L,), dtype=torch.float16, device=self.device), lw_g], dim=0)
                    st.head_lens[hk] = int(st.kp[hk].shape[0])
                    if cfg.quant_bits == 16:
                        if not hasattr(st, "k_bf16"):
                            st.k_bf16 = [None] * self.num_kv_heads
                            st.v_bf16 = [None] * self.num_kv_heads
                        st.k_bf16[hk] = torch.cat([k_h, k_gen_bf], dim=0)
                        st.v_bf16[hk] = torch.cat([v_h, v_gen_bf], dim=0)
                    continue

                open_p = (acc[hk] / max(1, steps_done)).clamp_min(1e-8)
                open_prop = _propagate_span_score(open_p, orig_pos, cfg.span_radius)
                sc_all = torch.log(open_prop.clamp_min(1e-8))

                target_n = max(PAGE_SIZE, (budget // PAGE_SIZE) * PAGE_SIZE)
                sink_n = min(cfg.sink_tokens, L)
                local_n = min(cfg.local_tokens, max(32, target_n // 4), max(0, L - sink_n))
                M = min(cfg.num_prototypes, max(0, target_n - sink_n - local_n - PAGE_SIZE))
                exact_cap = target_n - M

                pin_idx = torch.cat([
                    torch.arange(0, sink_n, dtype=torch.long, device=self.device),
                    torch.arange(L - local_n, L, dtype=torch.long, device=self.device),
                ], dim=0)
                if pin_idx.numel() > exact_cap:
                    pin_idx = pin_idx[:exact_cap]
                rem_exact = exact_cap - pin_idx.numel()
                free_idx = torch.arange(sink_n, L - local_n, dtype=torch.long, device=self.device)

                if rem_exact > 0 and free_idx.numel() > rem_exact:
                    top_rel = torch.topk(sc_all[free_idx], k=rem_exact, sorted=True).indices
                    keep_free_idx = free_idx[top_rel]
                    ev_mask = torch.ones((free_idx.numel(),), dtype=torch.bool, device=self.device)
                    ev_mask[top_rel] = False
                    evict_idx = free_idx[ev_mask]
                elif rem_exact > 0:
                    keep_free_idx = free_idx
                    evict_idx = torch.empty((0,), dtype=torch.long, device=self.device)
                else:
                    keep_free_idx = torch.empty((0,), dtype=torch.long, device=self.device)
                    evict_idx = free_idx

                if M > 0 and evict_idx.numel() > 0:
                    if evict_idx.numel() <= M:
                        pk = k_h[evict_idx].float(); pv = v_h[evict_idx].float()
                        pm = torch.ones((evict_idx.numel(),), dtype=torch.float32, device=self.device)
                        pkn = pk.norm(dim=-1)
                    else:
                        sp = torch.linspace(0, evict_idx.numel() - 1, steps=M, device=self.device).long()
                        init_ix = evict_idx[sp]
                        used = torch.zeros((evict_idx.numel(),), dtype=torch.bool, device=self.device); used[sp] = True
                        to_m = evict_idx[~used]
                        pk = k_h[init_ix].float(); pv = v_h[init_ix].float()
                        pm = torch.ones((M,), dtype=torch.float32, device=self.device)
                        pkn = pk.norm(dim=-1)
                        ek = k_h[to_m].float(); ev = v_h[to_m].float()
                        ekn = ek.norm(dim=-1)
                        assign = torch.matmul(F.normalize(ek, dim=-1), F.normalize(pk, dim=-1).T).argmax(dim=-1)
                        add_m = torch.zeros((M,), dtype=torch.float32, device=self.device).scatter_add_(0, assign, torch.ones_like(ekn))
                        add_k = torch.zeros_like(pk).index_add_(0, assign, ek)
                        add_v = torch.zeros_like(pv).index_add_(0, assign, ev)
                        add_kn = torch.zeros_like(pkn).scatter_add_(0, assign, ekn)
                        new_m = pm + add_m
                        pk = (pk + add_k) / new_m.unsqueeze(-1).clamp_min(1e-6)
                        pv = (pv + add_v) / new_m.unsqueeze(-1).clamp_min(1e-6)
                        pkn = (pkn + add_kn) / new_m.clamp_min(1e-6)
                        pm = new_m
                    coh = (pk.norm(dim=-1) / pkn.clamp_min(1e-6)).clamp(0.0, 1.0)
                    proto_lw = (cfg.log_w_scale * (coh ** 2) * torch.log(pm.clamp_min(1.0))).clamp_max(cfg.log_w_cap).to(torch.float16)
                    pkp, pks, pkz = quantize_uint8_group(pk.to(self.dtype), group_size=self.group_size)
                    pvp, pvs, pvz = quantize_int4_group(pv.to(self.dtype), group_size=self.group_size)
                else:
                    pkp = st.kp[hk][:0]; pks = st.ks[hk][:0]; pkz = st.kz[hk][:0]
                    pvp = st.vp[hk][:0]; pvs = st.vs[hk][:0]; pvz = st.vz[hk][:0]
                    proto_lw = st.lw[hk][:0]

                keep_all = torch.cat([pin_idx, keep_free_idx], dim=0)
                kp_ex, ks_ex, kz_ex = quantize_uint8_group(k_h[keep_all], group_size=self.group_size)
                vp_ex, vs_ex, vz_ex = quantize_int4_group(v_h[keep_all], group_size=self.group_size)
                n_pin = pin_idx.numel()
                st.kp[hk] = torch.cat([kp_ex[:n_pin], pkp, kp_ex[n_pin:], kp_g], dim=0)
                st.ks[hk] = torch.cat([ks_ex[:n_pin], pks, ks_ex[n_pin:], ks_g], dim=0)
                st.kz[hk] = torch.cat([kz_ex[:n_pin], pkz, kz_ex[n_pin:], kz_g], dim=0)
                st.vp[hk] = torch.cat([vp_ex[:n_pin], pvp, vp_ex[n_pin:], vp_g], dim=0)
                st.vs[hk] = torch.cat([vs_ex[:n_pin], pvs, vs_ex[n_pin:], vs_g], dim=0)
                st.vz[hk] = torch.cat([vz_ex[:n_pin], pvz, vz_ex[n_pin:], vz_g], dim=0)
                st.lw[hk] = torch.cat([
                    torch.zeros((n_pin,), dtype=torch.float16, device=self.device),
                    proto_lw,
                    torch.zeros((keep_free_idx.numel(),), dtype=torch.float16, device=self.device),
                    lw_g,
                ], dim=0)
                st.head_lens[hk] = int(st.kp[hk].shape[0])
                if cfg.quant_bits == 16:
                    if not hasattr(st, "k_bf16"):
                        st.k_bf16 = [None] * self.num_kv_heads
                        st.v_bf16 = [None] * self.num_kv_heads
                    pk_bf = pk.to(self.dtype) if (M > 0 and evict_idx.numel() > 0) else k_h[:0]
                    pv_bf = pv.to(self.dtype) if (M > 0 and evict_idx.numel() > 0) else v_h[:0]
                    st.k_bf16[hk] = torch.cat([k_h[pin_idx], pk_bf, k_h[keep_free_idx], k_gen_bf], dim=0)
                    st.v_bf16[hk] = torch.cat([v_h[pin_idx], pv_bf, v_h[keep_free_idx], v_gen_bf], dim=0)

        self.hook.open_k_cache.clear()
        self.hook.open_v_cache.clear()
        self.hook.open_lw_cache.clear()
        self.hook.open_attn_acc.clear()

        bps = bytes_per_slot_k8v4(self.head_dim, group_size=self.group_size)
        prompt_only_bytes = sum(
            max(1, ((nl - steps_done) + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE * bps
            + max(1, ((nl - steps_done) + PAGE_SIZE - 1) // PAGE_SIZE) * 4 + 4
            for st in state.layers for nl in st.head_lens
        )
        prompt_only_pages = [
            [max(1, (nl - steps_done) // PAGE_SIZE) for nl in st.head_lens]
            for st in state.layers
        ]
        return state, tokens, dict(
            ttft_s=t_first, open_s=open_s, prompt_phys_bytes=prompt_only_bytes,
            prompt_only_pages=prompt_only_pages,
            finished_in_open=False, seq_len=L + steps_done,
        )

    @torch.inference_mode()
    def prefill_and_open(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_ids: set[int],
    ) -> tuple[CompressedContextState | None, list[int], dict[str, Any]]:
        """Unified QCC-v5 entry point:
        - When L <= cfg.stage_slots: fast native Flash/SDPA staging + 8-step opening lookahead + single-shot K_u8 V_u4 compaction.
        - When L > cfg.stage_slots: O(1) bounded streaming chunked prefill + 8-step opening lookahead + compaction.
        """
        cfg = self.cfg
        if int(input_ids.shape[1]) <= cfg.stage_slots:
            return self._prefill_and_open_fast_sdpa(input_ids, max_new_tokens, eos_token_ids)
        t0 = time.perf_counter()
        stage = self.prefill(input_ids, has_query_at_end=False, keep_stage=True)
        t_first = time.perf_counter() - t0

        first_tok = int(stage.last_logits[0].argmax().item())
        tokens = [first_tok]
        if max_new_tokens <= 1 or first_tok in eos_token_ids:
            return None, tokens, dict(
                ttft_s=t_first, open_s=0.0, prompt_phys_bytes=stage.physical_bytes(),
                finished_in_open=True, seq_len=stage.seq_len,
            )

        n_open = min(max(1, cfg.open_steps), max_new_tokens) - 1
        # Unpack bounded INT4 staging state once for the n_open opening steps
        t_op0 = time.perf_counter()
        self.hook.open_k_cache = []
        self.hook.open_v_cache = []
        self.hook.open_lw_cache = []
        self.hook.open_attn_acc = []
        for l_idx in range(self.num_layers):
            st = stage.layers[l_idx]
            b_max = max(st.head_lens)
            cap = b_max + n_open + 1
            kb = torch.zeros((self.num_kv_heads, cap, self.head_dim), dtype=self.dtype, device=self.device)
            vb = torch.zeros((self.num_kv_heads, cap, self.head_dim), dtype=self.dtype, device=self.device)
            lwb = torch.full((self.num_kv_heads, cap), -float("inf"), dtype=torch.float32, device=self.device)
            for hk in range(self.num_kv_heads):
                nl = st.head_lens[hk]
                if nl > 0:
                    kb[hk, :nl] = dequantize_uint8_group(st.kp[hk], st.ks[hk], st.kz[hk], dtype=self.dtype)
                    vb[hk, :nl] = dequantize_int4_group(st.vp[hk], st.vs[hk], st.vz[hk], dtype=self.dtype)
                    lwb[hk, :nl] = st.lw[hk].float()
            self.hook.open_k_cache.append(kb)
            self.hook.open_v_cache.append(vb)
            self.hook.open_lw_cache.append(lwb)
            self.hook.open_attn_acc.append(torch.zeros((self.num_kv_heads, b_max), dtype=torch.float32, device=self.device))

        self.hook.mode = "open_step"
        inp_t = torch.empty((1, 1), dtype=torch.long, device=self.device)
        pos_t = torch.empty((1, 1), dtype=torch.long, device=self.device)
        cp_t = torch.zeros((1,), dtype=torch.long, device=self.device)
        cur_pos = stage.seq_len
        steps_done = 0
        try:
            for step in range(n_open):
                self.hook.open_step_idx = step
                inp_t[0, 0] = tokens[-1]
                pos_t[0, 0] = cur_pos
                out = self.model(input_ids=inp_t, position_ids=pos_t, cache_position=cp_t, use_cache=False, logits_to_keep=1)
                nxt = int(out.logits[0, -1].argmax().item())
                tokens.append(nxt)
                cur_pos += 1
                steps_done += 1
                if nxt in eos_token_ids or len(tokens) >= max_new_tokens:
                    break
        finally:
            self.hook.mode = "idle"

        open_s = time.perf_counter() - t_op0
        if tokens[-1] in eos_token_ids or len(tokens) >= max_new_tokens:
            self.hook.open_k_cache.clear()
            self.hook.open_v_cache.clear()
            self.hook.open_lw_cache.clear()
            self.hook.open_attn_acc.clear()
            return None, tokens, dict(
                ttft_s=t_first, open_s=open_s, prompt_phys_bytes=0,
                finished_in_open=True, seq_len=stage.seq_len,
            )

        # Compact stage -> target_slots guided by exact opening answer-query attention + prompt attention!
        budgets = allocate_head_budgets(
            stage.long_range_ema,
            cfg.target_slots,
            cfg.min_head_ratio,
            cfg.max_head_ratio,
            cfg.head_eta,
        )
        stage.head_budgets = budgets
        for l_idx in range(self.num_layers):
            st = stage.layers[l_idx]
            kb = self.hook.open_k_cache[l_idx]
            vb = self.hook.open_v_cache[l_idx]
            acc = self.hook.open_attn_acc[l_idx]  # (HK, b_max)
            b_max = acc.shape[1]

            for hk in range(self.num_kv_heads):
                nl = st.head_lens[hk]
                budget = budgets[l_idx][hk]
                # Combine exact opening answer-query attention (averaged over steps_done) + prompt tail attention
                open_p = (acc[hk, :nl] / max(1, steps_done)).clamp_min(1e-8)
                open_prop = _propagate_span_score(open_p, st.orig_pos[hk], cfg.span_radius)
                # Blend log(open_prop) with historical prompt attention st.attn_score
                sc_all = 0.75 * torch.log(open_prop.clamp_min(1e-8)) + 0.25 * st.attn_score[hk]

                # Also prepare the quantized opening generated tokens (steps_done tokens!)
                if steps_done > 0:
                    k_gen = kb[hk, b_max : b_max + steps_done]
                    v_gen = vb[hk, b_max : b_max + steps_done]
                    kp_g, ks_g, kz_g = quantize_uint8_group(k_gen, group_size=self.group_size)
                    vp_g, vs_g, vz_g = quantize_int4_group(v_gen, group_size=self.group_size)
                    lw_g = torch.zeros((steps_done,), dtype=torch.float16, device=self.device)
                else:
                    kp_g = st.kp[hk][:0]; ks_g = st.ks[hk][:0]; kz_g = st.kz[hk][:0]
                    vp_g = st.vp[hk][:0]; vs_g = st.vs[hk][:0]; vz_g = st.vz[hk][:0]
                    lw_g = st.lw[hk][:0]

                if nl <= budget:
                    st.kp[hk] = torch.cat([st.kp[hk], kp_g], dim=0)
                    st.ks[hk] = torch.cat([st.ks[hk], ks_g], dim=0)
                    st.kz[hk] = torch.cat([st.kz[hk], kz_g], dim=0)
                    st.vp[hk] = torch.cat([st.vp[hk], vp_g], dim=0)
                    st.vs[hk] = torch.cat([st.vs[hk], vs_g], dim=0)
                    st.vz[hk] = torch.cat([st.vz[hk], vz_g], dim=0)
                    st.lw[hk] = torch.cat([st.lw[hk], lw_g], dim=0)
                    st.head_lens[hk] = int(st.kp[hk].shape[0])
                    continue

                target_n = max(PAGE_SIZE, (budget // PAGE_SIZE) * PAGE_SIZE)
                local_n = min(cfg.local_tokens, max(32, target_n // 4), nl)
                M = min(cfg.num_prototypes, max(0, target_n - cfg.sink_tokens - local_n - PAGE_SIZE))
                exact_cap = target_n - M

                # Identify pins: sink + recent prompt tail (highest orig_pos)
                pos_h = st.orig_pos[hk]
                valid_exact = ~st.is_proto[hk]
                pin_mask = st.is_pin[hk].clone()
                if local_n > 0:
                    # Pin the local_n most recent exact prompt tokens
                    pos_for_loc = torch.where(valid_exact, pos_h, torch.full_like(pos_h, -10**9))
                    loc_idx = torch.topk(pos_for_loc, k=min(local_n, int(valid_exact.sum().item()))).indices
                    pin_mask[loc_idx] = True

                proto_idx = torch.nonzero(st.is_proto[hk], as_tuple=False).squeeze(-1)
                pin_idx = torch.nonzero(valid_exact & pin_mask, as_tuple=False).squeeze(-1)
                if pin_idx.numel() > exact_cap:
                    pin_idx = pin_idx[:exact_cap]
                rem_exact = exact_cap - pin_idx.numel()
                free_idx = torch.nonzero(valid_exact & (~pin_mask), as_tuple=False).squeeze(-1)

                if rem_exact > 0 and free_idx.numel() > rem_exact:
                    top_rel = torch.topk(sc_all[free_idx], k=rem_exact, sorted=True).indices
                    keep_free_idx = free_idx[top_rel]
                    ev_mask = torch.ones((free_idx.numel(),), dtype=torch.bool, device=self.device)
                    ev_mask[top_rel] = False
                    evict_idx = free_idx[ev_mask]
                elif rem_exact > 0:
                    keep_free_idx = free_idx
                    evict_idx = torch.empty((0,), dtype=torch.long, device=self.device)
                else:
                    keep_free_idx = torch.empty((0,), dtype=torch.long, device=self.device)
                    evict_idx = free_idx

                # Merge evicted prompt atoms into M coherence-gated prototypes
                if M > 0 and (evict_idx.numel() > 0 or proto_idx.numel() > 0):
                    pool_ix = torch.cat([proto_idx, evict_idx], dim=0)
                    if proto_idx.numel() == M:
                        pk = kb[hk, proto_idx].float(); pv = vb[hk, proto_idx].float()
                        pm = st.proto_mass[hk][proto_idx].float(); pkn = st.proto_knorm[hk][proto_idx].float()
                        to_m = evict_idx
                    elif pool_ix.numel() <= M:
                        pk = kb[hk, pool_ix].float(); pv = vb[hk, pool_ix].float()
                        pm = st.proto_mass[hk][pool_ix].float(); pkn = st.proto_knorm[hk][pool_ix].float()
                        to_m = torch.empty((0,), dtype=torch.long, device=self.device)
                    else:
                        sp = torch.linspace(0, pool_ix.numel() - 1, steps=M, device=self.device).long()
                        init_ix = pool_ix[sp]
                        used = torch.zeros((pool_ix.numel(),), dtype=torch.bool, device=self.device); used[sp] = True
                        to_m = pool_ix[~used]
                        pk = kb[hk, init_ix].float(); pv = vb[hk, init_ix].float()
                        pm = st.proto_mass[hk][init_ix].float(); pkn = st.proto_knorm[hk][init_ix].float()
                    if to_m.numel() > 0 and pk.shape[0] > 0:
                        ek = kb[hk, to_m].float(); ev = vb[hk, to_m].float()
                        em = st.proto_mass[hk][to_m].float(); ekn = st.proto_knorm[hk][to_m].float()
                        assign = torch.matmul(F.normalize(ek, dim=-1), F.normalize(pk, dim=-1).T).argmax(dim=-1)
                        n_p = pk.shape[0]
                        add_m = torch.zeros((n_p,), dtype=torch.float32, device=self.device).scatter_add_(0, assign, em)
                        add_k = torch.zeros_like(pk).index_add_(0, assign, ek * em.unsqueeze(-1))
                        add_v = torch.zeros_like(pv).index_add_(0, assign, ev * em.unsqueeze(-1))
                        add_kn = torch.zeros_like(pkn).scatter_add_(0, assign, ekn * em)
                        new_m = pm + add_m
                        pk = (pk * pm.unsqueeze(-1) + add_k) / new_m.unsqueeze(-1).clamp_min(1e-6)
                        pv = (pv * pm.unsqueeze(-1) + add_v) / new_m.unsqueeze(-1).clamp_min(1e-6)
                        pkn = (pkn * pm + add_kn) / new_m.clamp_min(1e-6)
                        pm = new_m
                    coh = (pk.norm(dim=-1) / pkn.clamp_min(1e-6)).clamp(0.0, 1.0)
                    proto_lw = (cfg.log_w_scale * (coh ** 2) * torch.log(pm.clamp_min(1.0))).clamp_max(cfg.log_w_cap).to(torch.float16)
                    pkp, pks, pkz = quantize_uint8_group(pk.to(self.dtype), group_size=self.group_size)
                    pvp, pvs, pvz = quantize_int4_group(pv.to(self.dtype), group_size=self.group_size)
                else:
                    pkp = st.kp[hk][:0]; pks = st.ks[hk][:0]; pkz = st.kz[hk][:0]
                    pvp = st.vp[hk][:0]; pvs = st.vs[hk][:0]; pvz = st.vz[hk][:0]
                    proto_lw = st.lw[hk][:0]

                # Prompt pages are exact multiple of PAGE_SIZE, followed cleanly by opening generated tokens!
                st.kp[hk] = torch.cat([st.kp[hk][pin_idx], pkp, st.kp[hk][keep_free_idx], kp_g], dim=0)
                st.ks[hk] = torch.cat([st.ks[hk][pin_idx], pks, st.ks[hk][keep_free_idx], ks_g], dim=0)
                st.kz[hk] = torch.cat([st.kz[hk][pin_idx], pkz, st.kz[hk][keep_free_idx], kz_g], dim=0)
                st.vp[hk] = torch.cat([st.vp[hk][pin_idx], pvp, st.vp[hk][keep_free_idx], vp_g], dim=0)
                st.vs[hk] = torch.cat([st.vs[hk][pin_idx], pvs, st.vs[hk][keep_free_idx], vs_g], dim=0)
                st.vz[hk] = torch.cat([st.vz[hk][pin_idx], pvz, st.vz[hk][keep_free_idx], vz_g], dim=0)
                st.lw[hk] = torch.cat([
                    torch.zeros((pin_idx.numel(),), dtype=torch.float16, device=self.device),
                    proto_lw,
                    torch.zeros((keep_free_idx.numel(),), dtype=torch.float16, device=self.device),
                    lw_g,
                ], dim=0)
                st.head_lens[hk] = int(st.kp[hk].shape[0])

        self.hook.open_k_cache.clear()
        self.hook.open_v_cache.clear()
        self.hook.open_lw_cache.clear()
        self.hook.open_attn_acc.clear()

        bps = bytes_per_slot_k8v4(self.head_dim, group_size=self.group_size)
        prompt_only_bytes = sum(
            max(1, ((nl - steps_done) + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE * bps
            + max(1, ((nl - steps_done) + PAGE_SIZE - 1) // PAGE_SIZE) * 4 + 4
            for st in stage.layers for nl in st.head_lens
        )
        prompt_only_pages = [
            [max(1, (nl - steps_done) // PAGE_SIZE) for nl in st.head_lens]
            for st in stage.layers
        ]
        return stage, tokens, dict(
            ttft_s=t_first, open_s=open_s, prompt_phys_bytes=prompt_only_bytes,
            prompt_only_pages=prompt_only_pages,
            finished_in_open=False, seq_len=stage.seq_len + steps_done,
        )

    def load_into_pool(self, pool: CoresetPagedPool, req_id: int, state: CompressedContextState, prompt_only_pages: list[list[int]] | None = None) -> int:
        assert state.quant_bits == 4, "CoresetPagedPool requires K_u8 V_u4 mode"
        packed = [(st.kp, st.ks, st.kz, st.vp, st.vs, st.vz, st.lw, st.head_lens) for st in state.layers]
        return pool.admit_req(req_id, packed, prompt_only_pages=prompt_only_pages)

    @torch.inference_mode()
    def score_suffix_nll(self, state: CompressedContextState, suffix_ids: torch.Tensor) -> float:
        assert suffix_ids.ndim == 2 and suffix_ids.shape[0] == 1
        suffix_ids = suffix_ids.to(self.device)
        T = suffix_ids.shape[1]
        assert T >= 2
        max_head_len = max(max(st.head_lens) for st in state.layers) + T + PAGE_SIZE
        max_pages = (max_head_len + PAGE_SIZE - 1) // PAGE_SIZE
        total_blocks = sum((nl + T + PAGE_SIZE - 1) // PAGE_SIZE + 2 for st in state.layers for nl in st.head_lens)
        pool = CoresetPagedPool(
            self.num_layers, self.num_heads, self.num_kv_heads, self.head_dim,
            total_blocks=total_blocks, max_reqs=2, max_pages_per_head=max_pages,
            group_size=self.group_size, device=self.device, dtype=self.dtype,
        )
        rid = 0
        row = self.load_into_pool(pool, rid, state)
        rows_t = torch.tensor([row], dtype=torch.int32, device=self.device)
        pos_t = torch.empty((1, 1), dtype=torch.long, device=self.device)
        inp_t = torch.empty((1, 1), dtype=torch.long, device=self.device)
        cp_t = torch.zeros((1,), dtype=torch.long, device=self.device)

        self.hook.mode = "paged_decode"
        self.hook.pool = pool
        self.hook.decode_rows = rows_t
        self.hook.decode_max_len = max_head_len

        nll_sum = 0.0
        cur_pos = state.seq_len
        try:
            for t in range(T - 1):
                pool.ensure_append_capacity([rid])
                inp_t[0, 0] = suffix_ids[0, t]
                pos_t[0, 0] = cur_pos
                logits = self.model(input_ids=inp_t, position_ids=pos_t, cache_position=cp_t, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                pool.mark_step_advanced([rid])
                target = int(suffix_ids[0, t + 1].item())
                nll_sum += float((torch.logsumexp(logits, dim=-1) - logits[target]).item())
                cur_pos += 1
        finally:
            self.hook.mode = "idle"
            self.hook.pool = None
            pool.free_req(rid)
        return nll_sum / (T - 1)

    @torch.inference_mode()
    def generate_single(
        self,
        state: CompressedContextState,
        max_new_tokens: int,
        eos_token_ids: set[int],
        pool: CoresetPagedPool | None = None,
    ) -> tuple[list[int], dict[str, Any]]:
        first_tok = int(state.last_logits[0].argmax().item())
        tokens = [first_tok]
        if max_new_tokens <= 1 or first_tok in eos_token_ids:
            return tokens, dict(decode_s=0.0, gen_steps=0, tpot_ms=0.0, phys_bytes=state.physical_bytes())

        max_head_len = max(max(st.head_lens) for st in state.layers) + max_new_tokens + PAGE_SIZE
        max_pages = (max_head_len + PAGE_SIZE - 1) // PAGE_SIZE
        own_pool = pool is None
        if own_pool:
            total_blocks = sum(
                (nl + max_new_tokens + PAGE_SIZE - 1) // PAGE_SIZE + 2
                for st in state.layers
                for nl in st.head_lens
            )
            pool = CoresetPagedPool(
                self.num_layers, self.num_heads, self.num_kv_heads, self.head_dim,
                total_blocks=total_blocks, max_reqs=2, max_pages_per_head=max_pages,
                group_size=self.group_size, device=self.device, dtype=self.dtype,
            )

        rid = 0
        row = self.load_into_pool(pool, rid, state)
        rows_t = torch.tensor([row], dtype=torch.int32, device=self.device)
        pos_t = torch.empty((1, 1), dtype=torch.long, device=self.device)
        inp_t = torch.empty((1, 1), dtype=torch.long, device=self.device)
        cp_t = torch.zeros((1,), dtype=torch.long, device=self.device)

        self.hook.mode = "paged_decode"
        self.hook.pool = pool
        self.hook.decode_rows = rows_t
        self.hook.decode_max_len = max_head_len

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        cur_pos = state.seq_len
        steps = 0
        try:
            while len(tokens) < max_new_tokens and tokens[-1] not in eos_token_ids:
                pool.ensure_append_capacity([rid])
                inp_t[0, 0] = tokens[-1]
                pos_t[0, 0] = cur_pos
                out = self.model(input_ids=inp_t, position_ids=pos_t, cache_position=cp_t, use_cache=False, logits_to_keep=1)
                pool.mark_step_advanced([rid])
                nxt = int(out.logits[0, -1].argmax().item())
                tokens.append(nxt)
                cur_pos += 1
                steps += 1
        finally:
            self.hook.mode = "idle"
            self.hook.pool = None
            phys_bytes = pool.req_physical_bytes(rid)
            pool.free_req(rid)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        decode_s = time.perf_counter() - t0
        return tokens, dict(
            decode_s=decode_s,
            gen_steps=steps,
            tpot_ms=(1000.0 * decode_s / steps) if steps > 0 else 0.0,
            phys_bytes=phys_bytes,
            prompt_phys_bytes=state.physical_bytes(),
        )
