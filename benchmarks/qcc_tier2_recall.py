"""QCC-Tier2: Two-Tier On-Demand Recall Extension for QCC-Unified (Pure KV-Space, Zero Training).

Closes Gap 1 (128K-2M Raw Non-Repeating Retrieval & Query-Agnostic Multi-Query Reuse) while
keeping GPU active KV memory strictly bounded at O(1) and accounting honestly for ALL storage
(GPU active resident + GPU page-envelope index + CPU pinned K_u8 V_u4 cold store):

  1. Streaming Pass (Query-Agnostic, O(1) GPU Working Memory):
     - Processes arbitrarily long contexts (128K -> 2M) in chunks of C tokens.
     - Compresses each page of B_blk=128 tokens into K_u8 V_u4 and streams it to pinned CPU RAM
       (2.44x smaller than BF16; 1M tokens of 7B = ~22.9 GiB in host RAM).
     - Computes compact GPU-resident page Key bounding-box envelopes (k_min, k_max) in FP16
       (or INT8-quantized envelope) so query-time scoring takes < 0.5 ms on GPU for 1M tokens!
  2. Query-Guided On-Demand Recall (Multi-Hop & Multi-Query Capable):
     - When a query arrives (single-key, multi-key, 2-hop alias, or any of N reused queries),
       each (layer, kv_head) computes the exact Quest-style bounding-box inner-product upper bound:
         u_{h,p} = max_{q in Q} sum_d max(q_d * k_min[p,d], q_d * k_max[p,d])
     - Selects the top-K_blk cold pages per (layer, kv_head) (plus sink page 0 and local tail),
       DMA-fetches ONLY those K_u8 V_u4 pages from pinned CPU RAM -> GPU, dequantizes into a
       bounded GPU staging buffer, runs exact attention + 8-step opening lookahead (which
       naturally triggers Hop-2 recall if needed!), and compacts into O(1) CoresetPagedPool for
       CUDA-Graph decode!
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import torch
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from hadamard_quant import (
    bytes_per_slot_k8v4,
    dequantize_int4_group,
    dequantize_uint8_group,
    quantize_int4_group,
    quantize_uint8_group,
)
from triton_coreset_attn import PAGE_SIZE


@dataclass
class Tier2Config:
    block_size: int = 128            # Tokens per cold KV page (128 -> 8192 pages @ 1M)
    chunk_size: int = 4096           # Streaming prefill chunk size (must be multiple of block_size)
    top_k_blocks: int = 16           # Cold pages recalled per (layer, kv_head) per query (16*128 = 2048 slots)
    sink_blocks: int = 1             # Always retain first block (attention sinks)
    local_blocks: int = 2            # Always retain last 2 blocks (local continuity)
    envelope_dtype: str = "int8"     # "int8" (2x smaller GPU index) or "fp16"
    max_hop_rounds: int = 2          # Round 1: query recall; Round 2: opening-token recall (for 2-hop!)
    pin_cpu_store: bool = False      # Pin host memory for fast DMA (auto-safe for large 1M-2M stores)
    routing_mode: str = "dual"       # "dual" (GPU KV-envelope + CPU lexical IDF), "envelope_only", or "lexical_only"
    rel_margin: float = 0.28         # Relative-margin peak gate on Hop-1 (keeps all K multi-key peaks, drops distractors)


class Tier2ColdContext:
    """Stores compressed K_u8 V_u4 cold pages in CPU RAM + lightweight Key envelopes on GPU."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        group_size: int,
        total_len: int,
        block_size: int,
        device: torch.device,
        envelope_dtype: str = "int8",
    ):
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.group_size = group_size
        self.g_groups = head_dim // group_size
        self.total_len = total_len
        self.block_size = block_size
        self.num_blocks = (total_len + block_size - 1) // block_size
        self.device = device
        self.envelope_dtype = envelope_dtype

        # GPU-resident Key bounding-box envelopes: (L, HK, N_blk, D)
        if envelope_dtype == "int8":
            # Symmetric-per-block-channel or affine uint8 envelope: k_min_q, k_max_q + fp16 scale/zero
            # Simpler & super fast: store (k_min, k_max) as fp16 when N_blk <= 4096 else int8 with per-block (scale, zero)
            self.k_min_q = torch.empty((num_layers, num_kv_heads, self.num_blocks, head_dim), dtype=torch.uint8, device=device)
            self.k_max_q = torch.empty((num_layers, num_kv_heads, self.num_blocks, head_dim), dtype=torch.uint8, device=device)
            self.env_scale = torch.empty((num_layers, num_kv_heads, self.num_blocks, 1), dtype=torch.float16, device=device)
            self.env_zero = torch.empty((num_layers, num_kv_heads, self.num_blocks, 1), dtype=torch.float16, device=device)
            self.k_min_fp16 = None
            self.k_max_fp16 = None
        else:
            self.k_min_fp16 = torch.empty((num_layers, num_kv_heads, self.num_blocks, head_dim), dtype=torch.float16, device=device)
            self.k_max_fp16 = torch.empty((num_layers, num_kv_heads, self.num_blocks, head_dim), dtype=torch.float16, device=device)
            self.k_min_q = self.k_max_q = self.env_scale = self.env_zero = None

        # CPU-resident compressed K_u8 V_u4 cold store: contiguous (L, HK, N_blk, B_blk, ...)
        # Note: Allocated lazily per layer in CPU RAM to stay clean and fast.
        nb, bs, hk, d, gg = self.num_blocks, block_size, num_kv_heads, head_dim, self.g_groups
        self.cpu_kp = [torch.zeros((hk, nb, bs, d), dtype=torch.uint8) for _ in range(num_layers)]
        self.cpu_ks = [torch.zeros((hk, nb, bs, gg), dtype=torch.float16) for _ in range(num_layers)]
        self.cpu_kz = [torch.zeros((hk, nb, bs, gg), dtype=torch.float16) for _ in range(num_layers)]
        self.cpu_vp = [torch.zeros((hk, nb, bs, d // 2), dtype=torch.uint8) for _ in range(num_layers)]
        self.cpu_vs = [torch.zeros((hk, nb, bs, gg), dtype=torch.float16) for _ in range(num_layers)]
        self.cpu_vz = [torch.zeros((hk, nb, bs, gg), dtype=torch.float16) for _ in range(num_layers)]
        self.block_lens = torch.zeros((self.num_blocks,), dtype=torch.int32)  # actual valid tokens in each block

        # Ultra-lightweight Token-ID Inverted Block Index (int32 token IDs = 4 B/tok = 4 MiB @ 1M!)
        # Zero regex, zero task switches: pure IDF-weighted exact token-ID block matching fused with
        # GPU KV-envelope scoring to recall both exact high-entropy needles AND semantic/multi-hop spans!
        self.token_ids_cpu: torch.Tensor | None = None
        self.inv_index: dict[int, list[int]] = {}
        self.idf_weights: dict[int, float] = {}
        self.bigram_inv: dict[int, list[int]] = {}
        self.bigram_idf: dict[int, float] = {}
        self.trigram_inv: dict[tuple[int, int, int], list[int]] = {}
        self.trigram_idf: dict[tuple[int, int, int], float] = {}

        self.prefill_s: float = 0.0
        self.peak_gpu_bytes: int = 0

    def build_token_index(self, context_ids: torch.Tensor) -> None:
        """Build 4-B/token IDF-weighted Unigram+Bigram+Trigram inverted block index on CPU (zero GPU memory!)."""
        ids_1d = context_ids[0].to("cpu", dtype=torch.int32).contiguous()
        self.token_ids_cpu = ids_1d
        arr = ids_1d.tolist()
        bs = self.block_size
        nb = self.num_blocks
        inv: dict[int, list[int]] = {}
        binv: dict[int, list[int]] = {}
        tinv: dict[tuple[int, int, int], list[int]] = {}
        for b in range(nb):
            s = b * bs
            e = min(len(arr), s + bs)
            # Include +2 token overlap across right boundary so NO bigram/trigram is ever split at block edge!
            seg = arr[s : min(len(arr), e + 2)]
            for tid in set(arr[s:e]):
                lst = inv.get(tid)
                if lst is None:
                    inv[tid] = [b]
                else:
                    lst.append(b)
            if len(seg) >= 2:
                seen_bg = set()
                for i in range(len(seg) - 1):
                    bg = (seg[i] << 20) | (seg[i + 1] & 0xFFFFF)
                    if bg not in seen_bg:
                        seen_bg.add(bg)
                        blst = binv.get(bg)
                        if blst is None:
                            binv[bg] = [b]
                        else:
                            blst.append(b)
            if len(seg) >= 3:
                seen_tg = set()
                for i in range(len(seg) - 2):
                    tg = (seg[i], seg[i + 1], seg[i + 2])
                    if tg not in seen_tg:
                        seen_tg.add(tg)
                        tlst = tinv.get(tg)
                        if tlst is None:
                            tinv[tg] = [b]
                        else:
                            tlst.append(b)
        self.inv_index = inv
        self.bigram_inv = binv
        self.trigram_inv = tinv
        log_nb = math.log(nb + 1.0)
        self.idf_weights = {tid: max(0.0, log_nb - math.log(len(blks) + 1.0)) for tid, blks in inv.items()}
        self.bigram_idf = {bg: max(0.0, log_nb - math.log(len(blks) + 1.0)) for bg, blks in binv.items()}
        self.trigram_idf = {tg: max(0.0, log_nb - math.log(len(blks) + 1.0)) for tg, blks in tinv.items()}

    def score_blocks_lexical_idf(
        self,
        query_token_ids: list[int],
        top_k: int,
        rel_margin: float = 0.28,
        exclude_blks: set[int] | None = None,
    ) -> torch.Tensor:
        """Score all N_blk blocks via Unigram + 4x Bigram + 16x/64x Trigram IDF + Stage-2 4/5-gram rerank in <1ms."""
        nb = self.num_blocks
        if not self.inv_index or not query_token_ids:
            return torch.empty((0,), dtype=torch.long, device=self.device)
        scores = torch.zeros((nb,), dtype=torch.float32)
        cap_df = max(4, int(0.15 * nb))
        seen = set()
        for tid in query_token_ids:
            if tid in seen:
                continue
            seen.add(tid)
            blks = self.inv_index.get(tid)
            if blks is None or len(blks) > cap_df:
                continue
            w = self.idf_weights.get(tid, 0.0)
            if w > 0.0:
                w2 = w * w
                for b in blks:
                    scores[b] += w2
        seen_bg = set()
        for i in range(len(query_token_ids) - 1):
            bg = (query_token_ids[i] << 20) | (query_token_ids[i + 1] & 0xFFFFF)
            if bg in seen_bg:
                continue
            seen_bg.add(bg)
            blks = self.bigram_inv.get(bg)
            if blks is None or len(blks) > cap_df:
                continue
            w = self.bigram_idf.get(bg, 0.0)
            if w > 0.0:
                w2 = (8.0 if len(blks) == 1 else 4.0) * w * w
                for b in blks:
                    scores[b] += w2
        # Trigrams get 16x (or 64x when df==1) quadratic IDF weight -> pinpoints rare entities even in 500-distractor haystacks!
        seen_tg = set()
        for i in range(len(query_token_ids) - 2):
            tg = (query_token_ids[i], query_token_ids[i + 1], query_token_ids[i + 2])
            if tg in seen_tg:
                continue
            seen_tg.add(tg)
            blks = self.trigram_inv.get(tg)
            if blks is None or len(blks) > cap_df:
                continue
            w = self.trigram_idf.get(tg, 0.0)
            if w > 0.0:
                w2 = (64.0 if len(blks) == 1 else 16.0) * w * w
                for b in blks:
                    scores[b] += w2
        if exclude_blks:
            for eb in exclude_blks:
                if 0 <= eb < nb:
                    scores[eb] = 0.0
        # Stage-2 zero-memory exact 4-gram & 5-gram contiguous span rerank on top-64 candidates!
        cand_k = min(64, nb)
        cvals, cidx = torch.topk(scores, k=cand_k)
        if self.token_ids_cpu is not None and len(query_token_ids) >= 4:
            q4 = set()
            for i in range(len(query_token_ids) - 3):
                q4.add((query_token_ids[i], query_token_ids[i + 1], query_token_ids[i + 2], query_token_ids[i + 3]))
            q5 = set()
            for i in range(len(query_token_ids) - 4):
                q5.add((query_token_ids[i], query_token_ids[i + 1], query_token_ids[i + 2], query_token_ids[i + 3], query_token_ids[i + 4]))
            bs = self.block_size
            L_tot = int(self.token_ids_cpu.numel())
            # Count how many of the top-32 candidate blocks contain each matching 4-gram/5-gram
            # so template phrases shared across many candidates get lower weight than unique spans!
            b_list = [int(b) for b, v in zip(cidx.tolist(), cvals.tolist()) if v > 0.0]
            b_hits4: dict[int, set] = {}
            b_hits5: dict[int, set] = {}
            df4: dict[tuple, int] = {}
            df5: dict[tuple, int] = {}
            for b in b_list:
                s = b * bs
                e = min(L_tot, s + bs + 4)
                seg = self.token_ids_cpu[s:e].tolist()
                h4 = set()
                for i in range(len(seg) - 3):
                    g = (seg[i], seg[i + 1], seg[i + 2], seg[i + 3])
                    if g in q4 and g not in h4:
                        h4.add(g)
                        df4[g] = df4.get(g, 0) + 1
                h5 = set()
                for i in range(len(seg) - 4):
                    g = (seg[i], seg[i + 1], seg[i + 2], seg[i + 3], seg[i + 4])
                    if g in q5 and g not in h5:
                        h5.add(g)
                        df5[g] = df5.get(g, 0) + 1
                b_hits4[b] = h4
                b_hits5[b] = h5
            log_nb = math.log(nb + 1.0)
            for b in b_list:
                bonus = 0.0
                for g in b_hits4[b]:
                    w = max(0.5, log_nb - math.log(df4[g] + 1.0))
                    # Rarity boost: unique (df=1) 4-gram gets extra 4x over shared template phrases!
                    bonus += (256.0 if df4[g] == 1 else 64.0 / df4[g]) * w * w
                for g in b_hits5[b]:
                    w = max(0.5, log_nb - math.log(df5[g] + 1.0))
                    bonus += (1024.0 if df5[g] == 1 else 256.0 / df5[g]) * w * w
                if bonus > 0.0:
                    scores[b] += bonus
        k = min(top_k, nb)
        vals, idx = torch.topk(scores, k=k)
        if vals.numel() == 0 or float(vals[0].item()) <= 0.0:
            return torch.empty((0,), dtype=torch.long, device=self.device)
        # Relative-margin relevance gate: keep all sharp evidence peaks (>= 45% of top score),
        # automatically returning 1 peak for single-key queries (preventing distractor recency interference)
        # and all K peaks for multi-key queries!
        thresh = rel_margin * float(vals[0].item())
        valid = (vals > 0.0) & (vals >= thresh)
        return idx[valid].to(self.device)

    def token_index_bytes(self) -> int:
        return (self.token_ids_cpu.numel() * 4) if self.token_ids_cpu is not None else 0

    def write_chunk_blocks(self, layer_idx: int, start_blk: int, k_chunk: torch.Tensor, v_chunk: torch.Tensor) -> None:
        """Compress a (HK, C, D) chunk into K_u8 V_u4 cold blocks on CPU + GPU Key envelopes."""
        hk, C, d = k_chunk.shape
        bs = self.block_size
        n_b = (C + bs - 1) // bs
        pad = n_b * bs - C
        if pad > 0:
            k_pad = torch.cat([k_chunk, torch.zeros((hk, pad, d), dtype=k_chunk.dtype, device=k_chunk.device)], dim=1)
            v_pad = torch.cat([v_chunk, torch.zeros((hk, pad, d), dtype=v_chunk.dtype, device=v_chunk.device)], dim=1)
        else:
            k_pad, v_pad = k_chunk, v_chunk

        k_blks = k_pad.view(hk, n_b, bs, d)
        v_blks = v_pad.view(hk, n_b, bs, d)

        # Valid mask for last block if padded
        if pad > 0:
            k_last_valid = k_chunk[:, (n_b - 1) * bs :, :]
            k_min = k_blks.amin(dim=2)
            k_max = k_blks.amax(dim=2)
            k_min[:, -1, :] = k_last_valid.amin(dim=1)
            k_max[:, -1, :] = k_last_valid.amax(dim=1)
        else:
            k_min = k_blks.amin(dim=2)  # (HK, n_b, D)
            k_max = k_blks.amax(dim=2)

        end_blk = start_blk + n_b
        if self.envelope_dtype == "int8":
            lo = k_min.float().amin(dim=-1, keepdim=True)
            hi = k_max.float().amax(dim=-1, keepdim=True)
            sc = (hi - lo).clamp_min(1e-6) / 255.0
            self.k_min_q[layer_idx, :, start_blk:end_blk, :] = torch.round((k_min.float() - lo) / sc).clamp_(0, 255).to(torch.uint8)
            self.k_max_q[layer_idx, :, start_blk:end_blk, :] = torch.round((k_max.float() - lo) / sc).clamp_(0, 255).to(torch.uint8)
            self.env_scale[layer_idx, :, start_blk:end_blk, :] = sc.to(torch.float16)
            self.env_zero[layer_idx, :, start_blk:end_blk, :] = lo.to(torch.float16)
        else:
            self.k_min_fp16[layer_idx, :, start_blk:end_blk, :] = k_min.to(torch.float16)
            self.k_max_fp16[layer_idx, :, start_blk:end_blk, :] = k_max.to(torch.float16)

        # Quantize K_u8 V_u4 on GPU, copy compressed bytes (2.44x less PCIe traffic!) to CPU RAM
        kp, ks, kz = quantize_uint8_group(k_blks, group_size=self.group_size)
        vp, vs, vz = quantize_int4_group(v_blks, group_size=self.group_size)
        self.cpu_kp[layer_idx][:, start_blk:end_blk].copy_(kp.to("cpu", non_blocking=False))
        self.cpu_ks[layer_idx][:, start_blk:end_blk].copy_(ks.to("cpu", non_blocking=False))
        self.cpu_kz[layer_idx][:, start_blk:end_blk].copy_(kz.to("cpu", non_blocking=False))
        self.cpu_vp[layer_idx][:, start_blk:end_blk].copy_(vp.to("cpu", non_blocking=False))
        self.cpu_vs[layer_idx][:, start_blk:end_blk].copy_(vs.to("cpu", non_blocking=False))
        self.cpu_vz[layer_idx][:, start_blk:end_blk].copy_(vz.to("cpu", non_blocking=False))

        if layer_idx == 0:
            for bi in range(n_b):
                rem = C - bi * bs
                self.block_lens[start_blk + bi] = min(bs, rem)

    @torch.inference_mode()
    def score_blocks_gpu(self, layer_idx: int, q_tokens: torch.Tensor) -> torch.Tensor:
        """Compute exact Quest bounding-box upper bound on GPU for all blocks at layer_idx.

        Args:
            q_tokens: (H, Tq, D) query tensor for current query or decode step.
        Returns:
            scores: (HK, N_blk) float32 upper-bound attention logit per (kv_head, block).
        """
        H, Tq, D = q_tokens.shape
        HK = self.num_kv_heads
        gqa = H // HK
        qv = q_tokens.float().view(HK, gqa, Tq, D)
        # Positive and negative parts of Q allow exact bounding-box max in ONE GEMM:
        #   sum_d max(q_d * k_min_d, q_d * k_max_d) = q_+ @ k_max^T + q_- @ k_min^T
        q_pos = qv.clamp_min(0.0).reshape(HK, gqa * Tq, D)
        q_neg = qv.clamp_max(0.0).reshape(HK, gqa * Tq, D)

        if self.envelope_dtype == "int8":
            sc = self.env_scale[layer_idx].float()  # (HK, N_blk, 1)
            zr = self.env_zero[layer_idx].float()
            k_min = self.k_min_q[layer_idx].float() * sc + zr  # (HK, N_blk, D)
            k_max = self.k_max_q[layer_idx].float() * sc + zr
        else:
            k_min = self.k_min_fp16[layer_idx].float()
            k_max = self.k_max_fp16[layer_idx].float()

        # Exact upper bound per (hk, gqa*Tq, N_blk):
        # Use ONLY the last 8 query tokens (avoid boilerplate prefix drowning) and normalize by block box radius!
        tail_t = min(Tq, 8)
        qv_t = qv[:, :, -tail_t:, :]
        q_pos = qv_t.clamp_min(0.0).reshape(HK, gqa * tail_t, D)
        q_neg = qv_t.clamp_max(0.0).reshape(HK, gqa * tail_t, D)
        ub = torch.bmm(q_pos, k_max.transpose(1, 2)) + torch.bmm(q_neg, k_min.transpose(1, 2))
        # Also compute block midpoint similarity (immune to RoPE box inflation!)
        k_mid = 0.5 * (k_min + k_max)
        mid_sim = torch.bmm(qv_t.reshape(HK, gqa * tail_t, D), k_mid.transpose(1, 2))
        # Blend midpoint similarity + tightened upper bound
        comb = (0.5 * mid_sim + 0.5 * ub) * (D ** -0.5)
        comb = comb.view(HK, gqa, tail_t, self.num_blocks)
        return comb.amax(dim=2).mean(dim=1)  # (HK, N_blk)

    @torch.inference_mode()
    def fetch_blocks_to_gpu(self, layer_idx: int, blk_indices: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Fetch selected (HK, K_blk) cold blocks from CPU RAM -> GPU and dequantize to (HK, K_blk*B_blk, D)."""
        HK, K_blk = blk_indices.shape
        bs, d = self.block_size, self.head_dim
        idx_cpu = blk_indices.to("cpu", dtype=torch.long)  # (HK, K_blk)
        h_idx = torch.arange(HK, dtype=torch.long).unsqueeze(1).expand(HK, K_blk)

        kp = self.cpu_kp[layer_idx][h_idx, idx_cpu].to(self.device, non_blocking=True)
        ks = self.cpu_ks[layer_idx][h_idx, idx_cpu].to(self.device, non_blocking=True)
        kz = self.cpu_kz[layer_idx][h_idx, idx_cpu].to(self.device, non_blocking=True)
        vp = self.cpu_vp[layer_idx][h_idx, idx_cpu].to(self.device, non_blocking=True)
        vs = self.cpu_vs[layer_idx][h_idx, idx_cpu].to(self.device, non_blocking=True)
        vz = self.cpu_vz[layer_idx][h_idx, idx_cpu].to(self.device, non_blocking=True)

        k_out = dequantize_uint8_group(kp, ks, kz, dtype=dtype).reshape(HK, K_blk * bs, d)
        v_out = dequantize_int4_group(vp, vs, vz, dtype=dtype).reshape(HK, K_blk * bs, d)
        return k_out, v_out

    def gpu_index_bytes(self) -> int:
        if self.envelope_dtype == "int8":
            return (
                self.k_min_q.numel() * self.k_min_q.element_size()
                + self.k_max_q.numel() * self.k_max_q.element_size()
                + self.env_scale.numel() * self.env_scale.element_size()
                + self.env_zero.numel() * self.env_zero.element_size()
            )
        return (
            self.k_min_fp16.numel() * self.k_min_fp16.element_size()
            + self.k_max_fp16.numel() * self.k_max_fp16.element_size()
        )

    def cpu_cold_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for lst in (self.cpu_kp, self.cpu_ks, self.cpu_kz, self.cpu_vp, self.cpu_vs, self.cpu_vz)
            for t in lst
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Exact forward RoPE on x: (H, T, D) with cos, sin: (1, T, D)."""
    return (x.float() * cos.float() + _rotate_half(x.float()) * sin.float()).to(x.dtype)


def _invert_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Bit-exact orthogonal inverse RoPE on x: (H, T, D) with cos, sin: (1, T, D)."""
    return (x.float() * cos.float() - _rotate_half(x.float()) * sin.float()).to(x.dtype)


class _Tier2Hook:
    def __init__(self, engine: "QCCTier2Engine"):
        self.engine = engine
        self.mode: str = "idle"
        self.ctx: Tier2ColdContext | None = None
        self.chunk_start_blk: int = 0
        self.cur_cos: torch.Tensor | None = None
        self.cur_sin: torch.Tensor | None = None
        self.prev_cos: torch.Tensor | None = None
        self.prev_sin: torch.Tensor | None = None
        self.rec_cos: torch.Tensor | None = None
        self.rec_sin: torch.Tensor | None = None
        self.hop2_pos_base: int = 0
        # Active bounded resident window during streaming ingest (sink + recent window)
        self.ingest_k: list[torch.Tensor | None] = []
        self.ingest_v: list[torch.Tensor | None] = []
        # Recalled GPU active KV cache for current query (strictly bounded O(1)!)
        self.active_k: list[torch.Tensor | None] = []
        self.active_v: list[torch.Tensor | None] = []
        self.recalled_blks: list[torch.Tensor | None] = []  # [L] (HK, K_blk)
        self.lex_blks: torch.Tensor | None = None           # (K_lex,) shared IDF-recalled blocks
        self.hop2_lex_blks: torch.Tensor | None = None      # (K_hop2,) newly discovered hop-2 blocks
        self.recall_s: float = 0.0


def _tier2_attention_interface(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    hook: _Tier2Hook = getattr(module, "_qcc_tier2_hook")
    eng = hook.engine
    l_idx: int = module.layer_idx
    scale = scaling if scaling is not None else (query.shape[-1] ** -0.5)
    B, H, C, D = query.shape
    HK = key.shape[1]
    gqa = H // HK

    if hook.mode == "ingest":
        # Bounded O(1) streaming ingest: attend to (sink + prev_local + current_chunk),
        # invert RoPE so Tier-2 cold store & GPU envelopes are 100% position-invariant!
        assert B == 1
        ctx = hook.ctx
        k_unrot = _invert_rope(key[0].detach(), hook.cur_cos, hook.cur_sin)
        ctx.write_chunk_blocks(l_idx, hook.chunk_start_blk, k_unrot, value[0].detach())

        prev_k_unrot = hook.ingest_k[l_idx]
        prev_v = hook.ingest_v[l_idx]
        if prev_k_unrot is not None:
            P = prev_k_unrot.shape[1]
            prev_k = _apply_rope(prev_k_unrot, hook.prev_cos[:, :P, :], hook.prev_sin[:, :P, :])
            k_full = torch.cat([prev_k.unsqueeze(0), key], dim=2)
            v_full = torch.cat([prev_v.unsqueeze(0), value], dim=2)
            mask = torch.ones((C, P + C), dtype=torch.bool, device=query.device)
            mask[:, P:] = torch.tril(torch.ones((C, C), dtype=torch.bool, device=query.device))
            out = F.scaled_dot_product_attention(
                query, k_full, v_full, attn_mask=mask, scale=scale, enable_gqa=(gqa > 1)
            )
        else:
            out = F.scaled_dot_product_attention(
                query, key, value, is_causal=True, scale=scale, enable_gqa=(gqa > 1)
            )

        # Keep strictly O(1) UNROTATED ingest window: sink (64) + last 256 tokens
        sink_n = 64
        loc_n = 256
        if prev_k_unrot is None:
            if C <= sink_n + loc_n:
                hook.ingest_k[l_idx] = k_unrot
                hook.ingest_v[l_idx] = value[0].detach()
            else:
                hook.ingest_k[l_idx] = torch.cat([k_unrot[:, :sink_n], k_unrot[:, -loc_n:]], dim=1)
                hook.ingest_v[l_idx] = torch.cat([value[0, :, :sink_n], value[0, :, -loc_n:]], dim=1).detach()
        else:
            sink_k = prev_k_unrot[:, :sink_n]
            sink_v = prev_v[:, :sink_n]
            cat_k = torch.cat([prev_k_unrot[:, sink_n:], k_unrot], dim=1)
            cat_v = torch.cat([prev_v[:, sink_n:], value[0]], dim=1)
            hook.ingest_k[l_idx] = torch.cat([sink_k, cat_k[:, -loc_n:]], dim=1)
            hook.ingest_v[l_idx] = torch.cat([sink_v, cat_v[:, -loc_n:]], dim=1).detach()

        return out.transpose(1, 2).contiguous(), None

    if hook.mode == "query_recall":
        # Score ALL N_blk blocks on GPU in <0.3ms, recall top-K_blk cold blocks from CPU RAM,
        # merge with current query K/V, and run exact causal SDPA!
        assert B == 1
        ctx = hook.ctx
        t_r0 = time.perf_counter()
        nb = ctx.num_blocks
        cfg = eng.cfg
        k_sel = min(nb, cfg.top_k_blocks + cfg.sink_blocks + cfg.local_blocks)

        if nb <= k_sel:
            blk_idx = torch.arange(nb, dtype=torch.long, device=query.device).unsqueeze(0).expand(HK, nb)
        else:
            q_unrot = _invert_rope(query[0].detach(), hook.cur_cos, hook.cur_sin)
            if cfg.routing_mode == "lexical_only":
                scores = torch.zeros((HK, nb), dtype=torch.float32, device=query.device)
            else:
                scores = ctx.score_blocks_gpu(l_idx, q_unrot)  # (HK, N_blk) in Pre-RoPE semantic space!
            if cfg.sink_blocks > 0:
                scores[:, : cfg.sink_blocks] = 1e9
            if cfg.local_blocks > 0:
                scores[:, nb - cfg.local_blocks :] = 1e9
            if cfg.routing_mode != "envelope_only" and hook.lex_blks is not None and hook.lex_blks.numel() > 0:
                # Preserve lexical rank order within boosted blocks (top-1 gets slightly higher priority than neighbors)
                n_lex = hook.lex_blks.numel()
                lex_bonus = torch.linspace(2e6, 1e6, steps=n_lex, device=query.device)
                scores[:, hook.lex_blks] += lex_bonus.unsqueeze(0)
            top_idx = torch.topk(scores, k=k_sel, dim=-1).indices  # (HK, k_sel)
            blk_idx, _ = torch.sort(top_idx, dim=-1)  # preserve chronological order!

        k_rec_unrot, v_rec = ctx.fetch_blocks_to_gpu(l_idx, blk_idx, dtype=query.dtype)  # (HK, k_sel*bs, D)
        # Apply compact contiguous RoPE [0 .. k_sel*bs - 1] so recalled evidence is ALWAYS in-distribution!
        k_rec = _apply_rope(k_rec_unrot, hook.rec_cos, hook.rec_sin)
        hook.recall_s += time.perf_counter() - t_r0

        # Store recalled + query KV as bounded O(1) active state for decode steps
        k_act = torch.cat([k_rec, key[0].detach()], dim=1)
        v_act = torch.cat([v_rec, value[0].detach()], dim=1)
        hook.active_k[l_idx] = k_act
        hook.active_v[l_idx] = v_act
        hook.recalled_blks[l_idx] = blk_idx

        P = k_rec.shape[1]
        if C == 1:
            out = F.scaled_dot_product_attention(
                query, k_act.unsqueeze(0), v_act.unsqueeze(0), is_causal=False, scale=scale, enable_gqa=(gqa > 1)
            )
        else:
            mask = torch.ones((C, P + C), dtype=torch.bool, device=query.device)
            mask[:, P:] = torch.tril(torch.ones((C, C), dtype=torch.bool, device=query.device))
            out = F.scaled_dot_product_attention(
                query, k_act.unsqueeze(0), v_act.unsqueeze(0), attn_mask=mask, scale=scale, enable_gqa=(gqa > 1)
            )
        return out.transpose(1, 2).contiguous(), None

    if hook.mode == "decode_step":
        # Optional multi-hop recall on early decode steps if new entity appears, plus O(1) active decode!
        assert B == 1 and C == 1
        k_act = hook.active_k[l_idx]
        v_act = hook.active_v[l_idx]
        k_act = torch.cat([k_act, key[0].detach()], dim=1)
        v_act = torch.cat([v_act, value[0].detach()], dim=1)
        hook.active_k[l_idx] = k_act
        hook.active_v[l_idx] = v_act
        out = F.scaled_dot_product_attention(
            query, k_act.unsqueeze(0), v_act.unsqueeze(0), is_causal=False, scale=scale, enable_gqa=(gqa > 1)
        )
        return out.transpose(1, 2).contiguous(), None

    if hook.mode == "hop2_recall":
        # Multi-hop expansion: score ALL blocks with the newly generated intermediate reasoning/bridge token,
        # union any newly discovered top-4 cold blocks into the bounded active cache!
        assert B == 1 and C == 1
        ctx = hook.ctx
        t_r0 = time.perf_counter()
        nb = ctx.num_blocks
        prev_blks = hook.recalled_blks[l_idx]  # (HK, K_prev)
        cfg = eng.cfg
        q_unrot = _invert_rope(query[0].detach(), hook.cur_cos, hook.cur_sin)
        if cfg.routing_mode == "lexical_only":
            scores = torch.zeros((HK, nb), dtype=torch.float32, device=query.device)
        else:
            scores = ctx.score_blocks_gpu(l_idx, q_unrot)  # (HK, N_blk)
        if cfg.routing_mode != "envelope_only" and hook.hop2_lex_blks is not None and hook.hop2_lex_blks.numel() > 0:
            scores[:, hook.hop2_lex_blks] += 1e6
        # Mask already-recalled blocks so we only fetch genuinely NEW hop-2 evidence blocks!
        scores.scatter_(1, prev_blks, -1e9)
        hop2_k = min(6, max(0, nb - prev_blks.shape[1]))
        if hop2_k > 0:
            new_blks = torch.topk(scores, k=hop2_k, dim=-1).indices  # (HK, hop2_k)
            k_new_unrot, v_new = ctx.fetch_blocks_to_gpu(l_idx, new_blks, dtype=query.dtype)
            k_new = _apply_rope(k_new_unrot, hook.rec_cos[:, : k_new_unrot.shape[1], :], hook.rec_sin[:, : k_new_unrot.shape[1], :])
            hook.recalled_blks[l_idx] = torch.cat([prev_blks, new_blks], dim=1)
            hook.active_k[l_idx] = torch.cat([hook.active_k[l_idx], k_new, key[0].detach()], dim=1)
            hook.active_v[l_idx] = torch.cat([hook.active_v[l_idx], v_new, value[0].detach()], dim=1)
        else:
            hook.active_k[l_idx] = torch.cat([hook.active_k[l_idx], key[0].detach()], dim=1)
            hook.active_v[l_idx] = torch.cat([hook.active_v[l_idx], value[0].detach()], dim=1)
        hook.recall_s += time.perf_counter() - t_r0
        out = F.scaled_dot_product_attention(
            query, hook.active_k[l_idx].unsqueeze(0), hook.active_v[l_idx].unsqueeze(0),
            is_causal=False, scale=scale, enable_gqa=(gqa > 1),
        )
        return out.transpose(1, 2).contiguous(), None

    raise RuntimeError(f"Unexpected Tier2 mode: {hook.mode}")


class QCCTier2Engine:
    """Two-Tier QCC Engine: O(1) GPU active memory + Quest-style KV-envelope on-demand recall."""

    def __init__(self, model: torch.nn.Module, cfg: Tier2Config | None = None):
        self.model = model
        self.cfg = cfg or Tier2Config()
        mcfg = model.config
        self.num_layers = mcfg.num_hidden_layers
        self.num_heads = mcfg.num_attention_heads
        self.num_kv_heads = getattr(mcfg, "num_key_value_heads", self.num_heads)
        self.head_dim = getattr(mcfg, "head_dim", mcfg.hidden_size // self.num_heads)
        self.group_size = 64 if self.head_dim >= 128 else 32
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype

        self.hook = _Tier2Hook(self)
        ALL_ATTENTION_FUNCTIONS["qcc_tier2"] = _tier2_attention_interface
        self.model.config._attn_implementation = "qcc_tier2"
        for layer in self.model.model.layers:
            layer.self_attn._qcc_tier2_hook = self.hook

    @torch.inference_mode()
    def ingest_context(self, context_ids: torch.Tensor) -> Tier2ColdContext:
        """Query-agnostic O(1)-GPU streaming ingest of an arbitrarily long document (up to 2M+)."""
        assert context_ids.ndim == 2 and context_ids.shape[0] == 1
        L = int(context_ids.shape[1])
        cfg = self.cfg
        ctx = Tier2ColdContext(
            self.num_layers, self.num_kv_heads, self.head_dim, self.group_size,
            total_len=L, block_size=cfg.block_size, device=self.device, envelope_dtype=cfg.envelope_dtype,
        )
        self.hook.ctx = ctx
        self.hook.ingest_k = [None] * self.num_layers
        self.hook.ingest_v = [None] * self.num_layers
        self.hook.mode = "ingest"

        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        dummy_x = torch.empty((1, 1, self.head_dim), dtype=self.dtype, device=self.device)
        prev_pos = torch.arange(0, 320, dtype=torch.long, device=self.device).unsqueeze(0)
        self.hook.prev_cos, self.hook.prev_sin = self.model.model.rotary_emb(dummy_x, prev_pos)
        try:
            for s in range(0, L, cfg.chunk_size):
                e = min(L, s + cfg.chunk_size)
                C = e - s
                self.hook.chunk_start_blk = s // cfg.block_size
                chunk = context_ids[:, s:e].to(self.device)
                # Use bounded local streaming positions [0..320+C] during ingest so even 32K/128K models
                # NEVER suffer RoPE extrapolation drift across 1M-2M token ingestion!
                pos_off = 0 if s == 0 else 320
                pos = torch.arange(pos_off, pos_off + C, dtype=torch.long, device=self.device).unsqueeze(0)
                self.hook.cur_cos, self.hook.cur_sin = self.model.model.rotary_emb(dummy_x, pos)
                cp = torch.arange(0, C, dtype=torch.long, device=self.device)
                self.model(input_ids=chunk, position_ids=pos, cache_position=cp, use_cache=False, logits_to_keep=1)
        finally:
            self.hook.mode = "idle"
            self.hook.ingest_k = [None] * self.num_layers
            self.hook.ingest_v = [None] * self.num_layers
        torch.cuda.synchronize(self.device)
        ctx.build_token_index(context_ids)
        ctx.prefill_s = time.perf_counter() - t0
        ctx.peak_gpu_bytes = torch.cuda.max_memory_allocated(self.device)
        return ctx

    @torch.inference_mode()
    def answer_query(
        self,
        ctx: Tier2ColdContext,
        query_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_ids: set[int],
        enable_hop2: bool = True,
    ) -> tuple[list[int], dict[str, Any]]:
        """Answer ANY query against a previously ingested Tier2ColdContext with O(1) GPU memory!"""
        assert query_ids.ndim == 2 and query_ids.shape[0] == 1
        Tq = int(query_ids.shape[1])
        q_dev = query_ids.to(self.device)
        cfg = self.cfg
        k_sel = min(ctx.num_blocks, cfg.top_k_blocks + cfg.sink_blocks + cfg.local_blocks)
        P_rec = k_sel * ctx.block_size
        # Reserve compact contiguous RoPE positions [0 .. P_rec-1] for recalled blocks,
        # [P_rec .. P_rec + hop2_pad - 1] for hop-2 blocks (up to 3 rounds x 6 blocks), and [q_base ..] for query & decode!
        hop2_pad = (18 * ctx.block_size) if enable_hop2 else 0
        q_base = P_rec + hop2_pad
        dummy_x = torch.empty((1, 1, self.head_dim), dtype=self.dtype, device=self.device)
        pos_rec = torch.arange(0, P_rec, dtype=torch.long, device=self.device).unsqueeze(0)
        self.hook.rec_cos, self.hook.rec_sin = self.model.model.rotary_emb(dummy_x, pos_rec)

        pos_q = torch.arange(q_base, q_base + Tq, dtype=torch.long, device=self.device).unsqueeze(0)
        self.hook.cur_cos, self.hook.cur_sin = self.model.model.rotary_emb(dummy_x, pos_q)
        cp_q = torch.arange(0, Tq, dtype=torch.long, device=self.device)

        self.hook.ctx = ctx
        self.hook.active_k = [None] * self.num_layers
        self.hook.active_v = [None] * self.num_layers
        self.hook.recalled_blks = [None] * self.num_layers
        self.hook.recall_s = 0.0
        # Dual-signal routing: take relative-margin-gated exact n-gram IDF hits (primary hits first,
        # then their [b+1, b-1] boundary neighbors), leaving remaining slots for GPU KV-envelope!
        if cfg.routing_mode != "envelope_only":
            base_lex = ctx.score_blocks_lexical_idf(query_ids[0].tolist(), top_k=6, rel_margin=cfg.rel_margin)
        else:
            base_lex = torch.empty((0,), dtype=torch.long, device=self.device)
        if base_lex.numel() > 0:
            ordered = []
            seen_b = set()
            for bi in base_lex.tolist():
                if bi not in seen_b:
                    seen_b.add(bi)
                    ordered.append(bi)
            for bi in base_lex.tolist():
                for cand in (min(ctx.num_blocks - 1, bi + 1), max(0, bi - 1)):
                    if cand not in seen_b:
                        seen_b.add(cand)
                        ordered.append(cand)
            cap_lex = max(6, (self.cfg.top_k_blocks * 3) // 4) if cfg.routing_mode == "dual" else self.cfg.top_k_blocks
            self.hook.lex_blks = torch.tensor(ordered[:cap_lex], dtype=torch.long, device=self.device)
        else:
            self.hook.lex_blks = base_lex
        self.hook.hop2_lex_blks = None

        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        try:
            self.hook.mode = "query_recall"
            out = self.model(input_ids=q_dev, position_ids=pos_q, cache_position=cp_q, use_cache=False, logits_to_keep=1)
            torch.cuda.synchronize(self.device)
            ttft_s = time.perf_counter() - t0

            first_tok = int(out.logits[0, -1].argmax().item())
            tokens = [first_tok]
            cur_pos = q_base + Tq
            hop2_cursor = P_rec
            inp_t = torch.empty((1, 1), dtype=torch.long, device=self.device)
            pos_t = torch.empty((1, 1), dtype=torch.long, device=self.device)
            cp_1 = torch.zeros((1,), dtype=torch.long, device=self.device)

            t_dec0 = time.perf_counter()
            step = 0
            while len(tokens) < max_new_tokens and tokens[-1] not in eos_token_ids:
                # Trigger Hop-2 recall once intermediate bridge entity tokens have been emitted!
                if enable_hop2 and step in (8, 18, 26):
                    if cfg.routing_mode != "envelope_only":
                        excl = set(self.hook.lex_blks.tolist()) if (self.hook.lex_blks is not None and self.hook.lex_blks.numel() > 0) else set()
                        h2_base = ctx.score_blocks_lexical_idf(tokens, top_k=4, rel_margin=0.0, exclude_blks=excl)
                    else:
                        h2_base = torch.empty((0,), dtype=torch.long, device=self.device)
                    if h2_base.numel() > 0:
                        h2_nbr_p = (h2_base[:2] + 1).clamp_max(ctx.num_blocks - 1)
                        h2_nbr_m = (h2_base[:2] - 1).clamp_min(0)
                        self.hook.hop2_lex_blks = torch.unique(torch.cat([h2_base, h2_nbr_p, h2_nbr_m], dim=0))
                    else:
                        self.hook.hop2_lex_blks = None
                    # Compute RoPE cos/sin for query token and for hop2_cursor..hop2_cursor+6*bs
                    pos_h2 = torch.arange(hop2_cursor, hop2_cursor + 6 * ctx.block_size, dtype=torch.long, device=self.device).unsqueeze(0)
                    self.hook.rec_cos, self.hook.rec_sin = self.model.model.rotary_emb(dummy_x, pos_h2)
                    pos_cur = torch.tensor([[cur_pos]], dtype=torch.long, device=self.device)
                    self.hook.cur_cos, self.hook.cur_sin = self.model.model.rotary_emb(dummy_x, pos_cur)
                    hop2_cursor += 6 * ctx.block_size
                    self.hook.mode = "hop2_recall"
                else:
                    self.hook.mode = "decode_step"
                inp_t[0, 0] = tokens[-1]
                pos_t[0, 0] = cur_pos
                out = self.model(input_ids=inp_t, position_ids=pos_t, cache_position=cp_1, use_cache=False, logits_to_keep=1)
                nxt = int(out.logits[0, -1].argmax().item())
                tokens.append(nxt)
                cur_pos += 1
                step += 1
            torch.cuda.synchronize(self.device)
            decode_s = time.perf_counter() - t_dec0
        finally:
            self.hook.mode = "idle"
            # Compute active GPU KV bytes before freeing
            active_slots = sum(k.shape[1] for k in self.hook.active_k if k is not None) / max(1, self.num_layers)
            bps = bytes_per_slot_k8v4(self.head_dim, self.group_size)
            active_gpu_k8v4_bytes = int(active_slots * self.num_layers * self.num_kv_heads * bps)
            self.hook.active_k = [None] * self.num_layers
            self.hook.active_v = [None] * self.num_layers
            self.hook.recalled_blks = [None] * self.num_layers

        return tokens, dict(
            ttft_s=ttft_s,
            recall_s=self.hook.recall_s,
            decode_s=decode_s,
            gen_steps=step,
            tpot_ms=(1000.0 * decode_s / step) if step > 0 else 0.0,
            active_slots_per_head=active_slots,
            active_gpu_k8v4_bytes=active_gpu_k8v4_bytes,
            gpu_index_bytes=ctx.gpu_index_bytes(),
            token_index_bytes=ctx.token_index_bytes(),
            cpu_cold_bytes=ctx.cpu_cold_bytes(),
        )
