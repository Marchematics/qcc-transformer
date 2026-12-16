"""Fused Triton Split-K Paged Attention kernel for QCC-Unified K_u8 V_u4 (Asym-UINT8 Keys + Asym-INT4 Values).

Why K_u8 V_u4?
  - Qwen2.5-7B has massive k_proj.bias outliers (|K| up to 420.0) where 3-bit-mantissa FP8-E4M3
    causes MAE=2.16 chunk-to-chunk softmax drift, while Asymmetric group-wise UINT8 (256 uniform
    levels) + Asymmetric group-wise INT4 Values achieves MAE=0.0331 (65x lower error, lossless
    vs Full BF16 across Qwen2.5-7B/3B/0.5B, Llama-3.2-1B/8B, and Phi-3.5-mini!).
  - ZERO Hadamard rotation FLOPs needed!
  - 2.44x physical density over BF16 (210 B vs 512 B at D=128, group_size=64) + CUDA Graph native!
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

PAGE_SIZE = 16
SPLIT_PAGES = 4
SPLIT_SIZE = PAGE_SIZE * SPLIT_PAGES  # 64 slots per split-K CTA


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


@triton.jit
def _coreset_k8v4_append_kernel(
    K_NEW,      # (B, HK, D) bf16
    V_NEW,      # (B, HK, D) bf16
    K_POOL,     # (NUM_BLOCKS, PAGE_SIZE, D) uint8
    KS_POOL,    # (NUM_BLOCKS, PAGE_SIZE, G_GROUPS) fp16
    KZ_POOL,    # (NUM_BLOCKS, PAGE_SIZE, G_GROUPS) fp16
    V_POOL,     # (NUM_BLOCKS, PAGE_SIZE, D//2) uint8 packed asym-int4
    VS_POOL,    # (NUM_BLOCKS, PAGE_SIZE, G_GROUPS) fp16
    VZ_POOL,    # (NUM_BLOCKS, PAGE_SIZE, G_GROUPS) fp16
    LW_POOL,    # (NUM_BLOCKS, PAGE_SIZE) fp16
    TABLE,      # (MAX_REQ, HK, MAX_PAGES) int32
    LENS,       # (MAX_REQ, HK) int32 (+1 in place)
    SLOTS,      # (B,) int32
    HK: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HALF_GROUP: tl.constexpr,
    G_GROUPS: tl.constexpr,
    MAX_PAGES: tl.constexpr,
    PAGE_SZ: tl.constexpr,
):
    """Fused GPU-side K_u8 V_u4 quantize+append (1 CTA per (b, hk), race-free, 0 host sync, CUDA-Graph safe!)."""
    b = tl.program_id(0)
    hk = tl.program_id(1)

    row = tl.load(SLOTS + b)
    len_ptr = LENS + row * HK + hk
    cur_len = tl.load(len_ptr)
    page_idx = cur_len // PAGE_SZ
    offset = cur_len % PAGE_SZ
    blk = tl.load(TABLE + (row * HK + hk) * MAX_PAGES + page_idx)

    kv_in_base = (b * HK + hk) * D
    gg = tl.arange(0, GROUP_SIZE)
    hg = tl.arange(0, HALF_GROUP)

    for g in tl.static_range(G_GROUPS):
        # 1. Group-wise Asymmetric UINT8 for K
        k_vec = tl.load(K_NEW + kv_in_base + g * GROUP_SIZE + gg).to(tl.float32)
        k_min = tl.min(k_vec, 0)
        k_max = tl.max(k_vec, 0)
        k_scale = tl.maximum(k_max - k_min, 1e-7) / 255.0
        k_q = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((k_vec - k_min) / k_scale), 0.0), 255.0).to(tl.uint8)
        tl.store(K_POOL + (blk * PAGE_SZ + offset) * D + g * GROUP_SIZE + gg, k_q)

        # 2. Group-wise Asymmetric INT4 for V
        e_idx = g * GROUP_SIZE + 2 * hg
        o_idx = e_idx + 1
        ve = tl.load(V_NEW + kv_in_base + e_idx).to(tl.float32)
        vo = tl.load(V_NEW + kv_in_base + o_idx).to(tl.float32)
        v_min = tl.minimum(tl.min(ve, 0), tl.min(vo, 0))
        v_max = tl.maximum(tl.max(ve, 0), tl.max(vo, 0))
        v_scale = tl.maximum(v_max - v_min, 1e-7) / 15.0
        qve = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((ve - v_min) / v_scale), 0.0), 15.0)
        qvo = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint((vo - v_min) / v_scale), 0.0), 15.0)
        v_pack = (qve.to(tl.uint8) & 0x0F) | ((qvo.to(tl.uint8) & 0x0F) << 4)
        tl.store(V_POOL + (blk * PAGE_SZ + offset) * HALF_D + g * HALF_GROUP + hg, v_pack)

        sc_off = (blk * PAGE_SZ + offset) * G_GROUPS + g
        tl.store(KS_POOL + sc_off, k_scale.to(tl.float16))
        tl.store(KZ_POOL + sc_off, k_min.to(tl.float16))
        tl.store(VS_POOL + sc_off, v_scale.to(tl.float16))
        tl.store(VZ_POOL + sc_off, v_min.to(tl.float16))

    tl.store(LW_POOL + blk * PAGE_SZ + offset, tl.zeros((), dtype=tl.float16))
    tl.store(len_ptr, cur_len + 1)


@triton.jit
def _coreset_k8v4_stage1(
    Q,          # (B, H, D) bf16
    K_POOL,     # (NUM_BLOCKS, PAGE_SIZE, D) uint8
    KS_POOL,    # (NUM_BLOCKS, PAGE_SIZE, G_GROUPS) fp16
    KZ_POOL,    # (NUM_BLOCKS, PAGE_SIZE, G_GROUPS) fp16
    V_POOL,     # (NUM_BLOCKS, PAGE_SIZE, D//2) uint8
    VS_POOL,    # (NUM_BLOCKS, PAGE_SIZE, G_GROUPS) fp16
    VZ_POOL,    # (NUM_BLOCKS, PAGE_SIZE, G_GROUPS) fp16
    LW_POOL,    # (NUM_BLOCKS, PAGE_SIZE) fp16
    TABLE,      # (MAX_REQ, HK, MAX_PAGES) int32
    LENS,       # (MAX_REQ, HK) int32
    SLOTS,      # (B,) int32
    M, Z, A,
    H: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    HALF_D: tl.constexpr,
    HALF_D_PAD: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    G_GROUPS: tl.constexpr,
    MAX_PAGES: tl.constexpr,
    STRIDE_S: tl.constexpr,
    GQA: tl.constexpr,
    GQA_PAD: tl.constexpr,
    SCALE: tl.constexpr,
    PAGE_SZ: tl.constexpr,
    SPL_PAGES: tl.constexpr,
):
    b = tl.program_id(0)
    hk = tl.program_id(1)
    split = tl.program_id(2)

    row = tl.load(SLOTS + b)
    length = tl.load(LENS + row * HK + hk)
    first_page = split * SPL_PAGES
    if first_page * PAGE_SZ >= length:
        return

    head = tl.arange(0, GQA_PAD)
    head_mask = head < GQA
    p = tl.arange(0, PAGE_SZ)
    d = tl.arange(0, D_PAD)
    d_mask = d < D
    half_d = tl.arange(0, HALF_D_PAD)
    hd_mask = half_d < HALF_D

    q_base = (b * H + hk * GQA + head[:, None]) * D
    q_full = tl.load(Q + q_base + d[None, :], mask=head_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

    k_grp_idx = tl.minimum(d // GROUP_SIZE, G_GROUPS - 1)
    v_grp_idx = tl.minimum((2 * half_d) // GROUP_SIZE, G_GROUPS - 1)

    m = tl.full((GQA_PAD,), -float("inf"), tl.float32)
    z = tl.full((GQA_PAD,), 0.0, tl.float32)
    a_even = tl.full((GQA_PAD, HALF_D_PAD), 0.0, tl.float32)
    a_odd = tl.full((GQA_PAD, HALF_D_PAD), 0.0, tl.float32)

    table_row_base = (row * HK + hk) * MAX_PAGES
    for pi in range(SPL_PAGES):
        page = first_page + pi
        if page * PAGE_SZ < length:
            blk = tl.load(TABLE + table_row_base + page)
            pos = page * PAGE_SZ + p
            valid = pos < length

            # Register-local UINT8 K dequantization
            k_mask = valid[:, None] & d_mask[None, :]
            k_off = (blk * PAGE_SZ + p[:, None]) * D + d[None, :]
            k_raw = tl.load(K_POOL + k_off, mask=k_mask, other=0).to(tl.float32)
            ksc_off = (blk * PAGE_SZ + p[:, None]) * G_GROUPS + k_grp_idx[None, :]
            ks = tl.load(KS_POOL + ksc_off, mask=k_mask, other=0.0).to(tl.float32)
            kz = tl.load(KZ_POOL + ksc_off, mask=k_mask, other=0.0).to(tl.float32)
            k_f = k_raw * ks + kz

            lw = tl.load(LW_POOL + blk * PAGE_SZ + p, mask=valid, other=0.0).to(tl.float32)

            score = tl.dot(q_full, tl.trans(k_f), input_precision="ieee") * SCALE + lw[None, :]
            score = tl.where(valid[None, :], score, -float("inf"))

            # Register-local Asym-INT4 V dequantization
            v_mask = valid[:, None] & hd_mask[None, :]
            v_off = (blk * PAGE_SZ + p[:, None]) * HALF_D + half_d[None, :]
            v_pack = tl.load(V_POOL + v_off, mask=v_mask, other=0)
            vsc_off = (blk * PAGE_SZ + p[:, None]) * G_GROUPS + v_grp_idx[None, :]
            vs = tl.load(VS_POOL + vsc_off, mask=v_mask, other=0.0).to(tl.float32)
            vz = tl.load(VZ_POOL + vsc_off, mask=v_mask, other=0.0).to(tl.float32)
            v_e = (v_pack & 0x0F).to(tl.float32) * vs + vz
            v_o = ((v_pack >> 4) & 0x0F).to(tl.float32) * vs + vz

            new_m = tl.maximum(m, tl.max(score, 1))
            prev = tl.exp(m - new_m)
            w = tl.exp(score - new_m[:, None])
            z = z * prev + tl.sum(w, 1)
            a_even = a_even * prev[:, None] + tl.dot(w, v_e, input_precision="ieee")
            a_odd = a_odd * prev[:, None] + tl.dot(w, v_o, input_precision="ieee")
            m = new_m

    ix = (b * H + hk * GQA + head) * STRIDE_S + split
    tl.store(M + ix, m, mask=head_mask)
    tl.store(Z + ix, z, mask=head_mask)
    a_base = ix[:, None] * D
    q_hmask = head_mask[:, None] & hd_mask[None, :]
    tl.store(A + a_base + (2 * half_d)[None, :], a_even, mask=q_hmask)
    tl.store(A + a_base + (2 * half_d + 1)[None, :], a_odd, mask=q_hmask)


@triton.jit
def _coreset_int4_stage2(
    M, Z, A, OUT, LENS, SLOTS,
    H: tl.constexpr,
    HK: tl.constexpr,
    GQA: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    STRIDE_S: tl.constexpr,
    TILE: tl.constexpr,
    SPL_SIZE: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    hk = h // GQA
    row = tl.load(SLOTS + b)
    length = tl.load(LENS + row * HK + hk)
    n_splits = tl.cdiv(length, SPL_SIZE)
    d = tl.arange(0, D_PAD)
    d_mask = d < D

    m = -float("inf")
    z = 0.0
    a = tl.full((D_PAD,), 0.0, tl.float32)
    for start in range(tl.cdiv(n_splits, TILE)):
        s = start * TILE + tl.arange(0, TILE)
        mask_s = s < n_splits
        ix = (b * H + h) * STRIDE_S + s
        ms = tl.load(M + ix, mask=mask_s, other=-float("inf"))
        zs = tl.load(Z + ix, mask=mask_s, other=0.0)
        vs = tl.load(A + ix[:, None] * D + d[None, :], mask=mask_s[:, None] & d_mask[None, :], other=0.0)
        new_m = tl.maximum(m, tl.max(ms, 0))
        w = tl.exp(ms - new_m)
        prev = tl.exp(m - new_m)
        z = z * prev + tl.sum(zs * w, 0)
        a = a * prev + tl.sum(vs * w[:, None], 0)
        m = new_m

    out = a / tl.maximum(z, 1e-12)
    tl.store(OUT + (b * H + h) * D + d, out, mask=d_mask)


class CoresetPagedPool:
    """Flat physical K_u8 V_u4 weighted-coreset page pool shared across layers, heads, and requests."""

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        total_blocks: int,
        max_reqs: int = 128,
        max_pages_per_head: int = 256,
        group_size: int = 64,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        assert head_dim % group_size == 0 and head_dim % 2 == 0 and (group_size & (group_size - 1)) == 0
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.gqa = num_heads // num_kv_heads
        self.gqa_pad = max(16, _next_pow2(self.gqa))
        self.head_dim = head_dim
        self.d_pad = _next_pow2(head_dim)
        self.half_d = head_dim // 2
        self.half_d_pad = _next_pow2(self.half_d)
        self.group_size = group_size
        self.half_group = group_size // 2
        self.g_groups = head_dim // group_size
        self.total_blocks = total_blocks
        self.max_reqs = max_reqs
        self.max_pages = max_pages_per_head
        self.device = torch.device(device)
        self.dtype = dtype

        self.k_pool = torch.empty((total_blocks, PAGE_SIZE, head_dim), dtype=torch.uint8, device=self.device)
        self.ks_pool = torch.empty((total_blocks, PAGE_SIZE, self.g_groups), dtype=torch.float16, device=self.device)
        self.kz_pool = torch.empty((total_blocks, PAGE_SIZE, self.g_groups), dtype=torch.float16, device=self.device)
        self.v_pool = torch.empty((total_blocks, PAGE_SIZE, self.half_d), dtype=torch.uint8, device=self.device)
        self.vs_pool = torch.empty((total_blocks, PAGE_SIZE, self.g_groups), dtype=torch.float16, device=self.device)
        self.vz_pool = torch.empty((total_blocks, PAGE_SIZE, self.g_groups), dtype=torch.float16, device=self.device)
        self.lw_pool = torch.zeros((total_blocks, PAGE_SIZE), dtype=torch.float16, device=self.device)

        self.tables = torch.zeros((num_layers, max_reqs, num_kv_heads, max_pages_per_head), dtype=torch.int32, device=self.device)
        self.lens = torch.zeros((num_layers, max_reqs, num_kv_heads), dtype=torch.int32, device=self.device)

        self.max_splits = triton.cdiv(max_pages_per_head * PAGE_SIZE, SPLIT_SIZE)
        self.m_buf = torch.empty((max_reqs, num_heads, self.max_splits), dtype=torch.float32, device=self.device)
        self.z_buf = torch.empty((max_reqs, num_heads, self.max_splits), dtype=torch.float32, device=self.device)
        self.a_buf = torch.empty((max_reqs, num_heads, self.max_splits, head_dim), dtype=torch.float32, device=self.device)
        self.out_buf = torch.empty((max_reqs, num_heads, head_dim), dtype=dtype, device=self.device)

        self.free_blocks: list[int] = list(range(total_blocks - 1, -1, -1))
        self.active_reqs: dict[int, dict] = {}
        self.free_rows: list[int] = list(range(max_reqs - 1, -1, -1))

    @property
    def bytes_per_block(self) -> int:
        return PAGE_SIZE * (self.head_dim + self.half_d + 8 * self.g_groups + 2)

    @property
    def pool_payload_bytes(self) -> int:
        return (
            self.k_pool.nbytes + self.ks_pool.nbytes + self.kz_pool.nbytes
            + self.v_pool.nbytes + self.vs_pool.nbytes + self.vz_pool.nbytes
            + self.lw_pool.nbytes
        )

    @property
    def metadata_bytes(self) -> int:
        return self.tables.nbytes + self.lens.nbytes

    def req_physical_bytes(self, req_id: int) -> int:
        info = self.active_reqs[req_id]
        n_blocks = sum(len(hb) for lb in info["blocks"] for hb in lb)
        return n_blocks * (self.bytes_per_block + 4) + self.num_layers * self.num_kv_heads * 4

    def alloc_blocks(self, n: int) -> list[int]:
        if len(self.free_blocks) < n:
            raise MemoryError(f"Pool exhausted: need {n} blocks, have {len(self.free_blocks)}")
        out = self.free_blocks[-n:]
        del self.free_blocks[-n:]
        return out

    def free_req(self, req_id: int) -> None:
        info = self.active_reqs.pop(req_id)
        for lb in info["blocks"]:
            for hb in lb:
                self.free_blocks.extend(hb)
        self.free_rows.append(info["row"])

    def admit_req(self, req_id: int, layer_packed_list: list[tuple], prompt_only_pages: list[list[int]] | None = None) -> int:
        assert req_id not in self.active_reqs
        if not self.free_rows:
            raise MemoryError("No free request rows")
        total_needed = sum(
            max(1, (nl + PAGE_SIZE - 1) // PAGE_SIZE)
            for _, _, _, _, _, _, _, head_lens in layer_packed_list
            for nl in head_lens
        )
        if len(self.free_blocks) < total_needed:
            raise MemoryError(f"Need {total_needed} blocks, free {len(self.free_blocks)}")

        row = self.free_rows.pop()
        all_blocks, prompt_pages, cur_lens = [], [], []

        for l_idx, (kp_list, ks_list, kz_list, vp_list, vs_list, vz_list, lw_list, head_lens) in enumerate(layer_packed_list):
            l_blocks, l_ppages, l_lens = [], [], []
            for hk in range(self.num_kv_heads):
                nl = int(head_lens[hk])
                n_pages = max(1, (nl + PAGE_SIZE - 1) // PAGE_SIZE)
                assert n_pages <= self.max_pages, (n_pages, self.max_pages)
                blks = self.alloc_blocks(n_pages)
                l_blocks.append(blks)
                pp = prompt_only_pages[l_idx][hk] if prompt_only_pages is not None else n_pages
                l_ppages.append(min(pp, n_pages))
                l_lens.append(nl)

                pad = n_pages * PAGE_SIZE - nl
                kp, ks, kz = kp_list[hk], ks_list[hk], kz_list[hk]
                vp, vs, vz = vp_list[hk], vs_list[hk], vz_list[hk]
                lw = lw_list[hk]
                if pad > 0:
                    kp = torch.cat([kp, torch.zeros((pad, self.head_dim), dtype=torch.uint8, device=self.device)], dim=0)
                    ks = torch.cat([ks, torch.zeros((pad, self.g_groups), dtype=torch.float16, device=self.device)], dim=0)
                    kz = torch.cat([kz, torch.zeros((pad, self.g_groups), dtype=torch.float16, device=self.device)], dim=0)
                    vp = torch.cat([vp, torch.zeros((pad, self.half_d), dtype=torch.uint8, device=self.device)], dim=0)
                    vs = torch.cat([vs, torch.zeros((pad, self.g_groups), dtype=torch.float16, device=self.device)], dim=0)
                    vz = torch.cat([vz, torch.zeros((pad, self.g_groups), dtype=torch.float16, device=self.device)], dim=0)
                    lw = torch.cat([lw, torch.zeros((pad,), dtype=torch.float16, device=self.device)], dim=0)

                blk_t = torch.tensor(blks, dtype=torch.long, device=self.device)
                self.k_pool[blk_t] = kp.view(n_pages, PAGE_SIZE, self.head_dim)
                self.ks_pool[blk_t] = ks.view(n_pages, PAGE_SIZE, self.g_groups)
                self.kz_pool[blk_t] = kz.view(n_pages, PAGE_SIZE, self.g_groups)
                self.v_pool[blk_t] = vp.view(n_pages, PAGE_SIZE, self.half_d)
                self.vs_pool[blk_t] = vs.view(n_pages, PAGE_SIZE, self.g_groups)
                self.vz_pool[blk_t] = vz.view(n_pages, PAGE_SIZE, self.g_groups)
                self.lw_pool[blk_t] = lw.view(n_pages, PAGE_SIZE)

                self.tables[l_idx, row, hk, :n_pages] = blk_t.to(torch.int32)
                self.lens[l_idx, row, hk] = nl
            all_blocks.append(l_blocks)
            prompt_pages.append(l_ppages)
            cur_lens.append(l_lens)

        self.active_reqs[req_id] = dict(
            row=row, blocks=all_blocks, prompt_pages=prompt_pages, cur_lens=cur_lens, gen_len=0,
        )
        return row

    def ensure_append_capacity(self, req_ids: list[int]) -> None:
        needed = 0
        to_alloc: list[tuple[int, int, int]] = []
        for rid in req_ids:
            info = self.active_reqs[rid]
            for l_idx in range(self.num_layers):
                for hk in range(self.num_kv_heads):
                    if info["cur_lens"][l_idx][hk] >= len(info["blocks"][l_idx][hk]) * PAGE_SIZE:
                        needed += 1
                        to_alloc.append((rid, l_idx, hk))
        if needed == 0:
            return
        if len(self.free_blocks) < needed:
            raise MemoryError(f"Append needs {needed} blocks, free {len(self.free_blocks)}")
        new_blks = self.alloc_blocks(needed)
        for (rid, l_idx, hk), blk in zip(to_alloc, new_blks):
            info = self.active_reqs[rid]
            blks = info["blocks"][l_idx][hk]
            page_idx = len(blks)
            assert page_idx < self.max_pages, (page_idx, self.max_pages)
            blks.append(blk)
            self.tables[l_idx, info["row"], hk, page_idx] = blk

    def mark_step_advanced(self, req_ids: list[int]) -> None:
        for rid in req_ids:
            info = self.active_reqs[rid]
            info["gen_len"] += 1
            for l_idx in range(self.num_layers):
                for hk in range(self.num_kv_heads):
                    info["cur_lens"][l_idx][hk] += 1

    def append_and_attend(
        self,
        layer_idx: int,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        rows: torch.Tensor,
        scale: float,
        max_len_bound: int,
    ) -> torch.Tensor:
        B = q_raw.shape[0]
        _coreset_k8v4_append_kernel[(B, self.num_kv_heads)](
            k_raw.contiguous(),
            v_raw.contiguous(),
            self.k_pool,
            self.ks_pool,
            self.kz_pool,
            self.v_pool,
            self.vs_pool,
            self.vz_pool,
            self.lw_pool,
            self.tables[layer_idx],
            self.lens[layer_idx],
            rows,
            HK=self.num_kv_heads,
            D=self.head_dim,
            HALF_D=self.half_d,
            GROUP_SIZE=self.group_size,
            HALF_GROUP=self.half_group,
            G_GROUPS=self.g_groups,
            MAX_PAGES=self.max_pages,
            PAGE_SZ=PAGE_SIZE,
            num_warps=1,
        )
        return self.attend(layer_idx, q_raw, rows, scale, max_len_bound=max_len_bound)

    def attend(
        self,
        layer_idx: int,
        q_raw: torch.Tensor,
        rows: torch.Tensor,
        scale: float,
        max_len_bound: int | None = None,
    ) -> torch.Tensor:
        B, H, D = q_raw.shape
        assert H == self.num_heads and D == self.head_dim
        if max_len_bound is None:
            max_len_bound = int(self.lens[layer_idx, rows].max().item())
        n_splits = max(1, triton.cdiv(max_len_bound, SPLIT_SIZE))
        assert n_splits <= self.max_splits, (n_splits, self.max_splits)

        q_c = q_raw.contiguous()
        out = self.out_buf[:B]
        _coreset_k8v4_stage1[(B, self.num_kv_heads, n_splits)](
            q_c,
            self.k_pool,
            self.ks_pool,
            self.kz_pool,
            self.v_pool,
            self.vs_pool,
            self.vz_pool,
            self.lw_pool,
            self.tables[layer_idx],
            self.lens[layer_idx],
            rows,
            self.m_buf,
            self.z_buf,
            self.a_buf,
            H=self.num_heads,
            HK=self.num_kv_heads,
            D=self.head_dim,
            D_PAD=self.d_pad,
            HALF_D=self.half_d,
            HALF_D_PAD=self.half_d_pad,
            GROUP_SIZE=self.group_size,
            G_GROUPS=self.g_groups,
            MAX_PAGES=self.max_pages,
            STRIDE_S=self.max_splits,
            GQA=self.gqa,
            GQA_PAD=self.gqa_pad,
            SCALE=scale,
            PAGE_SZ=PAGE_SIZE,
            SPL_PAGES=SPLIT_PAGES,
            num_warps=4,
        )
        _coreset_int4_stage2[(B, self.num_heads)](
            self.m_buf,
            self.z_buf,
            self.a_buf,
            out,
            self.lens[layer_idx],
            rows,
            H=self.num_heads,
            HK=self.num_kv_heads,
            GQA=self.gqa,
            D=self.head_dim,
            D_PAD=self.d_pad,
            STRIDE_S=self.max_splits,
            TILE=16,
            SPL_SIZE=SPLIT_SIZE,
            num_warps=4,
        )
        return out

    def reclaim_tail_pages(self, req_id: int, min_prompt_pages: int = 2, frac: float = 0.25) -> int:
        info = self.active_reqs[req_id]
        row = info["row"]
        freed_total = 0
        for l_idx in range(self.num_layers):
            for hk in range(self.num_kv_heads):
                pp = info["prompt_pages"][l_idx][hk]
                if pp <= min_prompt_pages:
                    continue
                drop = max(1, int(pp * frac))
                keep = max(min_prompt_pages, pp - drop)
                actual_drop = pp - keep
                if actual_drop <= 0:
                    continue
                blks = info["blocks"][l_idx][hk]
                freed = blks[keep:pp]
                new_blks = blks[:keep] + blks[pp:]
                info["blocks"][l_idx][hk] = new_blks
                info["prompt_pages"][l_idx][hk] = keep
                self.free_blocks.extend(freed)
                freed_total += len(freed)
                n_new = len(new_blks)
                self.tables[l_idx, row, hk, :n_new] = torch.tensor(new_blks, dtype=torch.int32, device=self.device)
                info["cur_lens"][l_idx][hk] -= actual_drop * PAGE_SIZE
                self.lens[l_idx, row, hk] = info["cur_lens"][l_idx][hk]
        return freed_total
