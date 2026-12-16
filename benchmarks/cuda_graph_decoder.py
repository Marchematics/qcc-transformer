"""CUDA-Graph accelerated single- and multi-request decoder for QCC-Unified CoresetPagedPool.

Eliminates Python/kernel-launch overhead so RTX 4090 decode hits true hardware bandwidth limits
for both single-request 128K-2M TPOT and high-concurrency continuous-batching serving.
"""
from __future__ import annotations

import time
import torch

from qcc_unified import QCCUnifiedEngine
from triton_coreset_attn import CoresetPagedPool


class CUDAGraphDecoder:
    """Captures exact CUDA Graphs per batch size for QCCUnifiedEngine + CoresetPagedPool."""

    def __init__(
        self,
        engine: QCCUnifiedEngine,
        pool: CoresetPagedPool,
        batch_sizes: list[int],
        max_len_bound: int,
    ):
        self.engine = engine
        self.pool = pool
        self.max_len_bound = max_len_bound
        self.max_b = max(batch_sizes)
        self.device = engine.device

        # Static graph input/output buffers
        self.inp_buf = torch.ones((self.max_b, 1), dtype=torch.long, device=self.device)
        self.pos_buf = torch.ones((self.max_b, 1), dtype=torch.long, device=self.device)
        self.rows_buf = torch.arange(self.max_b, dtype=torch.int32, device=self.device)
        self.cp_buf = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        self.eager_mode: bool = False

        if getattr(engine.model.config, "model_type", "") == "phi3":
            # Phi-3.5 LongRoPE performs a data-dependent host branch during forward
            # that blocks CUDA Graph stream capture; use eager paged Triton decode.
            self.eager_mode = True
        else:
            try:
                self._capture_all(batch_sizes)
            except RuntimeError as exc:
                print(f"[CUDAGraphDecoder] Graph capture unavailable ({exc}); falling back to eager paged decode.", flush=True)
                self.graphs.clear()
                self.eager_mode = True

    @torch.inference_mode()
    def _capture_all(self, batch_sizes: list[int]) -> None:
        """Warmup and capture exact bit-identical CUDA Graphs for each requested batch size."""
        assert not self.pool.active_reqs, "Capture graphs before admitting requests"
        # Temporarily set dummy blocks for rows 0..max_b-1 so capture reads valid memory
        dummy_blks = self.pool.alloc_blocks(self.pool.num_layers * self.pool.num_kv_heads * self.max_b)
        idx = 0
        for l in range(self.pool.num_layers):
            for r in range(self.max_b):
                for hk in range(self.pool.num_kv_heads):
                    blk = dummy_blks[idx]
                    idx += 1
                    self.pool.tables[l, r, hk, 0] = blk
                    self.pool.k_pool[blk].zero_()
                    self.pool.ks_pool[blk].zero_()
                    self.pool.kz_pool[blk].zero_()
                    self.pool.v_pool[blk].zero_()
                    self.pool.vs_pool[blk].zero_()
                    self.pool.vz_pool[blk].zero_()
                    self.pool.lw_pool[blk].zero_()

        self.engine.hook.mode = "paged_decode"
        self.engine.hook.pool = self.pool
        self.engine.hook.decode_max_len = self.max_len_bound

        cp_t = torch.zeros((1,), dtype=torch.long, device=self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        try:
            with torch.cuda.stream(stream):
                for b in batch_sizes:
                    self.engine.hook.decode_rows = self.rows_buf[:b]
                    inp = self.inp_buf[:b]
                    pos = self.pos_buf[:b]

                    # Warmup + capture reference
                    for _ in range(2):
                        self.pool.lens[:, :b, :].fill_(1)
                        ref = self.engine.model(input_ids=inp, position_ids=pos, cache_position=cp_t, use_cache=False, logits_to_keep=1).logits[:, -1].argmax(-1).clone()

                    g = torch.cuda.CUDAGraph()
                    self.pool.lens[:, :b, :].fill_(1)
                    stream.synchronize()
                    with torch.cuda.graph(g, stream=stream):
                        out_logits = self.engine.model(input_ids=inp, position_ids=pos, cache_position=cp_t, use_cache=False, logits_to_keep=1).logits[:, -1]
                        nxt_tok = out_logits.argmax(-1)
                    self.pool.lens[:, :b, :].fill_(1)
                    g.replay()
                    stream.synchronize()
                    assert torch.equal(nxt_tok, ref), f"Graph mismatch at B={b}"
                    self.graphs[b] = (g, nxt_tok)
        finally:
            self.engine.hook.mode = "idle"
            self.engine.hook.pool = None
            self.pool.lens[:, : self.max_b, :].zero_()
            self.pool.free_blocks.extend(dummy_blks)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def step(self, req_ids: list[int], last_tokens: list[int], positions: list[int]) -> list[int]:
        """Execute ONE CUDA-Graph (or eager paged fallback) batched decode step for active req_ids."""
        b = len(req_ids)
        self.pool.ensure_append_capacity(req_ids)
        rows = [self.pool.active_reqs[r]["row"] for r in req_ids]
        self.rows_buf[:b].copy_(torch.tensor(rows, dtype=torch.int32, device=self.device), non_blocking=True)
        self.inp_buf[:b, 0].copy_(torch.tensor(last_tokens, dtype=torch.long, device=self.device), non_blocking=True)
        self.pos_buf[:b, 0].copy_(torch.tensor(positions, dtype=torch.long, device=self.device), non_blocking=True)

        if self.eager_mode:
            self.engine.hook.mode = "paged_decode"
            self.engine.hook.pool = self.pool
            self.engine.hook.decode_max_len = self.max_len_bound
            self.engine.hook.decode_rows = self.rows_buf[:b]
            try:
                out_logits = self.engine.model(
                    input_ids=self.inp_buf[:b],
                    position_ids=self.pos_buf[:b],
                    cache_position=self.cp_buf,
                    use_cache=False,
                    logits_to_keep=1,
                ).logits[:, -1]
                nxt_tok = out_logits.argmax(-1)
            finally:
                self.engine.hook.mode = "idle"
                self.engine.hook.pool = None
            self.pool.mark_step_advanced(req_ids)
            return nxt_tok.tolist()

        assert b in self.graphs, f"Uncaptured batch size {b} (available: {sorted(self.graphs)})"
        g, nxt_tok = self.graphs[b]
        g.replay()
        self.pool.mark_step_advanced(req_ids)
        return nxt_tok.tolist()
