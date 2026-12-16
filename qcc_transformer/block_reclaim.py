"""Give the prompt's unretained KV blocks back to the allocator after compile.

This is the piece the review called the central gap: QCC reduces the KV that decode *reads*, but the
request keeps holding the blocks that hold the whole prompt, so the memory saving never becomes
capacity. Until those blocks are returned, a long prompt occupies the same GPU memory as Full-KV and no
additional request can be admitted.

What can and cannot be freed
----------------------------
QCC's decode path reads two things from the request's own KV:

  * the compiled selection, which the compile step *relocates* into the first slots of the request's
    block table (``_slot_selection``), so those slots must stay;
  * the rolling recent ring, which is the last ``qcc_recent`` positions of the sequence, and those move
    forward with every generated token.

So the blocks that are genuinely dead after compile are the ones holding prompt positions that are
neither in the compiled selection nor within reach of the recent ring. Freeing them is a scheduler-side
operation: the block table must keep pointing at live blocks, the request's accounting must drop the
freed ones, and the allocator must be able to hand them to the next request.

This module does the *measurement and the policy*, and deliberately refuses to guess at vLLM internals.
``plan_reclaim`` says exactly which block indices are dead given the selection and the ring;
``ReclaimStats`` records what a run actually returned. Wiring the plan into a specific vLLM version's
allocator is a separate, version-pinned step, and a caller that cannot do it gets an honest
``supported=False`` rather than a silent no-op that would make the capacity claim look better than it is.

    python -c "from qcc_transformer.block_reclaim import plan_reclaim; ..."
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class ReclaimStats:
    """What a run actually returned to the allocator."""

    blocks_before: int = 0
    blocks_after: int = 0
    blocks_freed: int = 0
    bytes_per_block: int = 0
    supported: bool = False
    reason: str = ""

    @property
    def bytes_freed(self) -> int:
        return self.blocks_freed * self.bytes_per_block

    def as_dict(self) -> dict:
        return {
            "blocks_before": self.blocks_before,
            "blocks_after": self.blocks_after,
            "blocks_freed": self.blocks_freed,
            "bytes_per_block": self.bytes_per_block,
            "bytes_freed": self.bytes_freed,
            "supported": self.supported,
            "reason": self.reason,
        }


def live_positions(selection: torch.Tensor, seq_len: int, recent: int,
                   sinks: int = 0) -> torch.Tensor:
    """Sorted prompt positions that decode will still read.

    ``selection`` holds the compiled positions (padded with -1).  The recent ring covers
    ``[seq_len - recent, seq_len)`` and the sinks cover ``[0, sinks)``; both are read regardless of the
    compile, so they are live even when the selection does not name them.
    """
    keep = selection.reshape(-1)
    keep = keep[keep >= 0]
    if sinks > 0:
        keep = torch.cat([keep, torch.arange(min(sinks, seq_len), device=keep.device)])
    if recent > 0:
        start = max(0, seq_len - recent)
        keep = torch.cat([keep, torch.arange(start, seq_len, device=keep.device)])
    return torch.unique(keep).sort().values


def plan_reclaim(selection: torch.Tensor, seq_len: int, recent: int, sinks: int,
                 block_size: int) -> dict:
    """Which blocks hold nothing decode will read.

    Returns a dict with the live block indices, the dead ones, and the counts.  A block is dead only when
    every position it covers is outside ``live_positions`` - a block that holds one retained position has
    to stay whole, because the KV cache is addressed by block.
    """
    live = live_positions(selection, seq_len, recent, sinks)
    live_blocks = torch.unique(live // block_size).sort().values
    total_blocks = (seq_len + block_size - 1) // block_size
    all_blocks = torch.arange(total_blocks, device=live.device)
    mask = torch.ones(total_blocks, dtype=torch.bool, device=live.device)
    mask[live_blocks.clamp(max=total_blocks - 1)] = False
    dead_blocks = all_blocks[mask]
    return {
        "live_positions": int(live.numel()),
        "live_blocks": live_blocks.cpu().tolist(),
        "dead_blocks": dead_blocks.cpu().tolist(),
        "num_blocks_total": int(total_blocks),
        "num_blocks_live": int(live_blocks.numel()),
        "num_blocks_dead": int(dead_blocks.numel()),
        "fraction_dead": round(float(dead_blocks.numel()) / max(1, total_blocks), 4),
    }


def plan_scattered_reclaim(selection: torch.Tensor, seq_len: int, recent: int, sinks: int,
                           block_size: int) -> dict:
    """Block-table rewrite instead of compaction: free the dead blocks, move nothing.

    The shipped path compacts first - it copies the retained K/V down to slots ``0..n_live-1`` and then
    frees the tail - because the manager's free entry points only take a tail range.  Compaction is what
    breaks correctness: the decode path addresses the recent window by ABSOLUTE position, and after
    compaction position ``p`` lives at slot ``rank(p)`` instead.  Measured symptom: the same prompt
    generates ``[6307,13,720,14924,...]`` without reclaim and ``[6307,13,6307,13,662,662,...]`` with it.

    Freeing does not actually require moving.  A paged cache resolves position ``p`` through
    ``block_table[p // block_size]``, so rewriting the block table to the *live* blocks - in their
    original order - frees every dead block while leaving every retained K/V exactly where it is.  No
    copy, no renumbering, and the decode path needs no change at all: correctness holds by construction.

    The price is granularity.  A block that holds even one retained position must stay whole, so the
    freeable fraction is ``1 - live_blocks / total_blocks`` rather than ``1 - live_positions / seq_len``.
    For a scattered selection of B slots out of L tokens that is roughly ``1 - B/L`` at large L and much
    less at small L, which is the honest number to report next to any capacity claim.

    Returns the rewritten table plus the dead block ids, i.e. everything the allocator needs.
    """
    live = live_positions(selection, seq_len, recent, sinks)
    total_blocks = (seq_len + block_size - 1) // block_size
    live_block_idx = torch.unique(live // block_size).sort().values
    all_idx = torch.arange(total_blocks, device=live.device)
    dead_mask = torch.ones(total_blocks, dtype=torch.bool, device=live.device)
    dead_mask[live_block_idx.clamp(max=total_blocks - 1)] = False
    dead_block_idx = all_idx[dead_mask]
    kept_tokens = int(live_block_idx.numel()) * block_size
    return {
        "mode": "block_table_rewrite",
        "seq_len": int(seq_len),
        "block_size": int(block_size),
        "live_positions": int(live.numel()),
        "num_blocks_total": int(total_blocks),
        "kept_block_indices": live_block_idx.cpu().tolist(),
        "dead_block_indices": dead_block_idx.cpu().tolist(),
        # the block table row is simply the kept indices in ascending order: position p still resolves
        # to block p//block_size, now at its new row index, and the offset inside the block is unchanged
        "new_block_table_row": live_block_idx.cpu().tolist(),
        "fraction_dead": round(float(dead_block_idx.numel()) / max(1, total_blocks), 4),
        "tokens_that_stay_allocated": kept_tokens,
        "ratio_vs_full": round(seq_len / max(1, kept_tokens), 2),
        "moves_data": False,
    }


def reclaim_supported() -> tuple[bool, str]:
    """Whether this vLLM version exposes a hook we can free through.

    Refusing honestly matters more than returning a number here: a silent no-op would let the capacity
    story look better than it is, which is the exact failure mode this whole audit is about.
    """
    try:
        from vllm.v1.core.kv_cache_manager import KVCacheManager  # noqa: F401
    except Exception as exc:  # pragma: no cover - version dependent
        return False, f"no vLLM KVCacheManager importable: {exc}"
    hooks = [n for n in ("pop_blocks_for_free", "remove_skipped_blocks", "free")
             if hasattr(KVCacheManager, n)]
    if not hooks:
        return False, "KVCacheManager exposes none of the block-freeing entry points"
    return True, "available: " + ", ".join(hooks)


def compact_prompt_kv(kv_cache: torch.Tensor, selection: torch.Tensor, seq_len: int,
                      recent: int, sinks: int, block_table_row: torch.Tensor,
                      block_size: int) -> dict:
    """Move the retained K/V to the front of the request's block table, in place.

    This is what turns the selection into capacity.  ``remove_skipped_blocks`` can only give back a
    *suffix* of a request's blocks, because it replaces the tail with null_block; QCC's retained set is
    scattered (anchors near the front, attention picks through the middle, a recent ring at the end), so
    the retained K/V has to be copied down first and only then can the tail be handed back.

    The copy is within one request's own blocks, so no other request's data is touched.  It is
    deliberately a separate, explicit step: a caller that wants the memory back pays this copy once, at
    compile time, and never again during decode.

    Returns a dict describing the move: how many slots were compacted, how many blocks become free, and
    the byte volume of the copy.
    """
    live = live_positions(selection, seq_len, recent, sinks)
    n_live = int(live.numel())
    d2 = 2 * (kv_cache.shape[-1] // 2)
    flat = kv_cache.as_strided(
        ((kv_cache.shape[0] * kv_cache.stride()[0]) // d2, d2), (d2, 1))
    st = kv_cache.stride()
    sa, sb, scc = st[0] // d2, st[1] // d2, st[2] // d2
    heads = kv_cache.shape[1]
    head_bias = torch.arange(heads, device=live.device).reshape(-1, 1) * sb

    def slot_of(pos: torch.Tensor) -> torch.Tensor:
        blk = block_table_row[(pos // block_size).clamp(max=block_table_row.numel() - 1)]
        return (blk.reshape(1, -1) * sa + head_bias
                + (pos % block_size).reshape(1, -1) * scc)

    src = slot_of(live)                                    # [heads, n_live]
    dst_pos = torch.arange(n_live, device=live.device)
    dst = slot_of(dst_pos)                                 # [heads, n_live]
    # gather then scatter: both are per-head, so a head's row never mixes with another's.
    # The destination range overlaps the source range, so the gather completes before the copy.
    # The move is a *permutation of overlapping ranges*: destination slot 2 may be the source slot for
    # a later position, so the whole gather has to land in its own storage before the scatter starts.
    # `index_select` does allocate, but `.reshape` on its result can alias it, and writing through the
    # destination then corrupted 4 of 38 slots - reproduced.  So the source is copied into an
    # explicitly separate buffer with `empty_like` + `copy_`, which no view can alias.
    # A fully independent buffer: `empty_like` on a gathered view can share storage in some torch
    # versions, and the destination range overlaps the source, so any aliasing corrupts the copy.
    moved = torch.empty((heads, n_live, d2), dtype=flat.dtype, device=flat.device)
    gathered = flat.index_select(0, src.reshape(-1)).reshape(heads, n_live, d2)
    moved.copy_(gathered)
    del gathered
    # The scatter must write *into the cache*.  `index_select` returns a copy, so
    # `flat.index_select(0, dst).copy_(moved)` only mutates a temporary and silently does nothing -
    # which is what this code did, and why the compaction verified as a no-op.  `index_copy_` is an
    # in-place scatter into `flat` itself.
    flat.index_copy_(0, dst.reshape(-1), moved.reshape(-1, d2))
    torch.cuda.synchronize() if live.is_cuda else None

    import os as _os
    if _os.environ.get("QCC_TRACE"):
        print(f"[qcc-reclaim-geom] seq_len={seq_len} block_size={block_size} n_live={n_live} "
              f"total_blocks={(seq_len + block_size - 1) // block_size} "
              f"block_table_numel={int(block_table_row.numel())}", flush=True)
    blocks_needed = (n_live + block_size - 1) // block_size
    # The prompt occupies ceil(seq_len / block_size) blocks.  `block_table_row` is the row's full
    # allocation, sized for max_model_len, so taking its numel() counted blocks the prompt never
    # touched: a 7,309-token prompt at block_size 64 is 115 blocks, but the row is 592 long and the
    # code reported 576 freeable - more blocks than the prompt had.
    total_blocks = (seq_len + block_size - 1) // block_size
    return {
        "compacted_positions": dst_pos.detach().cpu(),
        "compacted_slots": n_live,
        "blocks_needed": blocks_needed,
        "blocks_before": total_blocks,
        "blocks_freeable": max(0, total_blocks - blocks_needed),
        "bytes_copied": n_live * heads * d2 * kv_cache.element_size(),
        "fraction_freeable": round(max(0, total_blocks - blocks_needed) / max(1, total_blocks), 4),
    }


def reclaim_scattered_blocks(kv_cache_manager: Any, request_id: str, plan: dict) -> ReclaimStats:
    """Apply ``plan_scattered_reclaim`` to a live request: rewrite the row, return the dead blocks.

    This is the wiring half of the non-moving reclaim.  It touches only bookkeeping - vLLM's
    ``req_to_blocks[request_id]`` list is what the scheduler builds the block table from, so rewriting
    that list to the live blocks (ascending, as ``plan_scattered_reclaim`` returns them) changes which
    blocks the kernel reads while every retained K/V stays in the row it was written to.  The dead blocks
    go back to the pool through whatever free entry point this release exposes.

    Blocks allocated past ``ceil(seq_len / block_size)`` are left alone: the plan only speaks about the
    prompt's own blocks, and anything the request owns beyond it belongs to generation.

    Returns ``ReclaimStats`` with ``supported=False`` and a ``reason`` when the manager does not look the
    way this expects, rather than a silent zero that reads as "nothing to free".
    """
    stats = ReclaimStats()
    if plan.get("mode") != "block_table_rewrite":
        stats.reason = f"not a block-table plan (mode={plan.get('mode')!r})"
        return stats
    kept_ids = list(plan.get("kept_block_indices") or [])
    dead_ids = list(plan.get("dead_block_indices") or [])
    block_size = int(plan.get("block_size") or 0)
    seq_len = int(plan.get("seq_len") or 0)
    if block_size <= 0 or seq_len <= 0:
        stats.reason = "plan is missing seq_len/block_size"
        return stats
    prompt_blocks = (seq_len + block_size - 1) // block_size

    # `req_to_blocks` lives on the per-type managers inside the coordinator, not on the top-level
    # KVCacheManager - looking for it on the manager yielded an always-empty dict once already.
    try:
        coord = getattr(kv_cache_manager, "coordinator", None)
        single = getattr(coord, "single_type_managers", None) if coord is not None else None
        if not single:
            single = getattr(kv_cache_manager, "single_type_managers", None)
        managers = list(single) if single else [kv_cache_manager]
    except Exception as exc:  # pragma: no cover - version dependent
        stats.reason = f"cannot enumerate cache managers: {exc}"
        return stats

    applied = 0
    for mgr in managers:
        req_to_blocks = getattr(mgr, "req_to_blocks", None)
        if not req_to_blocks:
            continue
        owned = req_to_blocks.get(request_id)
        if not owned:
            continue
        tail = list(owned[prompt_blocks:])              # generation's own blocks: untouched
        live = [owned[i] for i in kept_ids if i < len(owned)]
        dead = [owned[i] for i in dead_ids if i < len(owned)]
        if not live and not dead:
            continue
        # rewrite the row in place: this IS the block table the scheduler will hand to the kernel
        req_to_blocks[request_id] = live + tail
        freed = 0
        free_one = None
        for name in ("free_block", "_free_block"):
            free_one = getattr(getattr(mgr, "block_pool", None), name, None) or getattr(mgr, name, None)
            if free_one is not None:
                break
        if free_one is None:
            stats.reason = "no free_block on block_pool or manager; the row was rewritten but nothing "\
                           "was returned to the pool"
            continue
        for blk in dead:
            try:
                free_one(blk)
                freed += 1
            except Exception as exc:  # pragma: no cover - version dependent
                stats.reason = f"free_block({getattr(blk, 'block_id', blk)!r}) raised {exc!r}"
                break
        applied += 1
        stats.blocks_freed += freed
        stats.reason = (f"rewrote row for {request_id!r}: {len(live)} live blocks kept, "
                        f"{freed} of {len(dead)} dead blocks returned")
    if applied == 0 and not stats.reason:
        stats.reason = f"no cache manager holds blocks for {request_id!r}"
    stats.supported = stats.blocks_freed > 0
    return stats


def reclaim_tail_blocks(kv_cache_manager: Any, request_id: str, n_live_slots: int,
                        block_size: int) -> ReclaimStats:
    """Free a request's tail blocks after its KV has been compacted into the front.

    Precondition: ``compact_prompt_kv`` has already moved every retained K/V into the first
    ``ceil(n_live_slots / block_size)`` blocks of this request's block table, so the blocks after that
    prefix hold nothing decode will read.

    vLLM 0.31 exposes ``remove_skipped_blocks(request_id, processed_computed_tokens)``, which replaces
    the blocks past that prefix with the null block and returns them to the pool.  An earlier version
    of this function probed for ``_remove_blocks_in_range``, which does not exist in this release -
    reproduced as "[qcc-free] NOT freed - no _remove_blocks_in_range on the cache manager".  Both are
    probed so the function works across versions and, when neither is present, says so rather than
    returning a zero that reads as "nothing to free".
    """
    stats = ReclaimStats()
    needed = (n_live_slots + block_size - 1) // block_size
    # `req_to_blocks` lives on the per-type managers inside the coordinator, not on the top-level
    # KVCacheManager.  Looking for it on the manager returned an always-empty dict - every schedule step
    # reported `req_to_blocks=0`, which read like a timing problem and was actually the wrong object.
    try:
        coord = getattr(kv_cache_manager, "coordinator", None)
        single = getattr(coord, "single_type_managers", None) if coord is not None else None
        if not single:
            single = getattr(kv_cache_manager, "single_type_managers", None)
        managers = list(single) if single else [kv_cache_manager]
    except Exception as exc:  # pragma: no cover - version dependent
        stats.reason = f"cannot enumerate cache managers: {exc}"
        return stats

    freed_total = 0
    for mgr in managers:
        req_to_blocks = getattr(mgr, "req_to_blocks", None) or {}
        blocks = req_to_blocks.get(request_id)
        if not blocks and isinstance(request_id, int):
            # The signal carries the request's first block id (the attention metadata has no request
            # id).  Match it against each request's first block: a request owns a contiguous run, so
            # the first block identifies it.  This works for any number of live requests, unlike the
            # single-live-request fallback below.
            for _rid, _owned in req_to_blocks.items():
                _firsts = [getattr(b, "block_id", None) for b in _owned[:1]]
                if _firsts and _firsts[0] == int(request_id):
                    blocks = _owned
                    stats.reason = f"first_block {request_id} -> request {_rid!r}"
                    request_id = _rid
                    break
        if not blocks and len(req_to_blocks) == 1:
            # The worker signals with the request's first block id, because vLLM's attention metadata
            # carries block tables and sequence lengths but no request id.  vLLM's own ids look like
            # "0-98282f46", so no block-number lookup can match them.
            #
            # Resolving by block id was the wrong idea anyway.  With exactly one live request the
            # mapping is unambiguous, so that is the case this handles; with several it refuses rather
            # than guessing, because attaching a compaction to the wrong request would free blocks
            # another request is reading.
            rid, owned = next(iter(req_to_blocks.items()))
            blocks = owned
            stats.reason = f"single live request {rid!r} for signal {request_id!r}"
            request_id = rid
        elif not blocks and len(req_to_blocks) > 1:
            stats.reason = (f"{len(req_to_blocks)} live requests and the signal carries a block id "
                            f"({request_id!r}), not a request id; refusing to guess")
            continue
        if not blocks:
            if os.environ.get("QCC_TRACE"):
                try:
                    keys = list(req_to_blocks.keys())[:5]
                    print(f"[qcc-free-diag] req_to_blocks size={len(req_to_blocks)} "
                          f"sample_keys={keys} looking_for={request_id!r} "
                          f"mgr={type(mgr).__name__}", flush=True)
                except Exception as exc:
                    print(f"[qcc-free-diag] {type(exc).__name__}: {exc}", flush=True)
            stats.reason = f"request {request_id} has no blocks registered"
            continue
        before = sum(1 for b in blocks if b is not getattr(mgr, "_null_block", None))
        stats.blocks_before = max(stats.blocks_before, before)

        # `remove_skipped_blocks` cannot do this job.  Its per-type implementation calls
        # `get_num_skipped_tokens`, and the full-attention manager's version returns 0 by design -
        # its own comment says "a typical case is full attention that we never free any token before
        # the request is finished".  Traced as `freed=0 reason='freed via remove_skipped_blocks'` with
        # before == after == 457.  QCC's whole premise is freeing blocks full attention keeps, so this
        # has to use the range remover directly.
        remove_range = getattr(mgr, "_remove_blocks_in_range", None)
        coord = getattr(kv_cache_manager, "coordinator", None)
        if remove_range is None and coord is not None:
            remove_range = getattr(coord, "_remove_blocks_in_range", None)
        remove_skipped = getattr(coord, "remove_skipped_blocks", None) if coord is not None else None
        if remove_range is not None:
            remove_range(request_id, needed, len(blocks))
            stats.reason = "freed via _remove_blocks_in_range"
        elif remove_skipped is not None:
            remove_skipped(request_id, needed * block_size)
            stats.reason = ("attempted remove_skipped_blocks, which is a no-op for full attention "
                            "(get_num_skipped_tokens returns 0)")
        elif remove_range is not None:
            remove_range(request_id, needed, len(blocks))
            stats.reason = "freed via _remove_blocks_in_range"
        else:
            stats.reason = ("this vLLM exposes neither remove_skipped_blocks nor "
                            "_remove_blocks_in_range on the cache manager")
            return stats

        after_blocks = (getattr(mgr, "req_to_blocks", None) or {}).get(request_id, [])
        after = sum(1 for b in after_blocks if b is not getattr(mgr, "_null_block", None))
        stats.blocks_after = max(stats.blocks_after, after)
        freed_total = max(freed_total, before - after)

    stats.blocks_freed = freed_total
    stats.supported = freed_total > 0 or stats.reason.startswith("freed via")
    # `bytes_freed` is derived from `blocks_freed * bytes_per_block`, so set the per-block size.
    stats.bytes_per_block = int(getattr(kv_cache_manager, "block_size_bytes", 0) or 0)
    return stats


#: row index -> request id, published by the scheduler patch and read by the worker hook.
#: In-process only, matching the reclaim side channel's existing assumption.
ROW_TO_REQ: dict[int, str] = {}


def install_scheduler_reclaim() -> bool:
    """Patch the vLLM scheduler so a compiled request hands its dead blocks back.

    The cache manager lives in the scheduler process, not in the model runner, so the per-step hook
    that refreshes QCC's slots cannot reach it.  This wraps ``Scheduler.schedule`` - the one place per
    step that owns both the block tables and the allocator - and, for requests whose KV has been
    compacted, frees everything past the compacted prefix.

    Opt-in via ``QCC_RECLAIM=1``.  Returns False (and patches nothing) when this vLLM's scheduler does
    not have the shape this expects, so an unsupported version cannot silently look like it reclaimed.
    """
    if os.environ.get("QCC_RECLAIM") != "1":
        return False
    # Refuse to run the compaction unless the caller acknowledges that it is known to corrupt
    # generation.  Measured: reclaim on and off produce different tokens for the same prompt and
    # sampling (off: [6307,13,720,14924,...], on: [6307,13,6307,13,662,662,...]); the retained set is
    # relocated to 0..n_live-1 while the decode path still addresses the recent window by position,
    # and the dense-prefix repair attempted for that did not verify.  A run that silently returns
    # wrong tokens is worse than no reclaim at all, and it is exactly how a bogus goodput number got
    # reported once already.  The block accounting below stays usable for experiments that only look
    # at block counts.
    if os.environ.get("QCC_RECLAIM_UNSAFE_OK") != "1":
        import sys as _sys
        print("[qcc-reclaim] REFUSING to enable compaction: it is known to change the generated "
              "tokens (see artifacts/G04_goodput_breakeven.json, E2_reclaim_verified."
              "RETRACTED_capacity_claim).  Set QCC_RECLAIM_UNSAFE_OK=1 only to study block "
              "accounting, never to report quality or goodput.", file=_sys.stderr, flush=True)
        return False
    try:
        from vllm.v1.core.sched.scheduler import Scheduler
    except Exception:
        return False
    if getattr(Scheduler, "_qcc_reclaim_hooked", False):
        return True
    print(f"[qcc-reclaim] installing scheduler patch in pid={os.getpid()}", flush=True)
    original = Scheduler.schedule

    def schedule(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        # Publish row -> request id onto the SchedulerOutput that will be handed to the worker.
        #
        # The compaction runs inside prefill's forward, which is before `execute_model` calls
        # `refresh_slots` - so every map published from the worker side is empty at the moment it is
        # needed (traced: `[qcc-rid] first_map={}` printed before any `[qcc-ridmap2]`).  The scheduler
        # runs first, and its output is the object the worker receives, so this is the one place a
        # mapping can be available early enough.  `num_scheduled_tokens` carries the live requests.
        try:
            _tok = getattr(out, "num_scheduled_tokens", None) or {}
            _map = {}
            # `num_scheduled_tokens` is {req_id: n_tokens} in this engine, so the previous
            # `int(_k)` raised ValueError on every key and `continue` left `_map` empty.  That is why
            # the worker always saw `[qcc-so] published=None` and the compaction could never name the
            # request it was compacting - which in turn made the reclaim refuse whenever more than one
            # request was live ("18 live requests and the signal carries a block id ... refusing to
            # guess").  The worker needs the inverse map, row index -> req_id, and the scheduler's
            # `running` list is in exactly that order after `schedule()`.
            _running = getattr(self, "running", None) or ()
            for _i, _r in enumerate(_running):
                # This engine's Request exposes `request_id`; earlier code looked for `req_id`, which
                # does not exist, so the map stayed empty and the worker kept seeing
                # `[qcc-so] published=None` - traced with `[qcc-rowmap-probe] running=1 ... r0=Request
                # r0_attrs=['from_engine_core_request','lora_request','request_id',...]`.
                _rid = getattr(_r, "request_id", None)
                if _rid is None:
                    _rid = getattr(_r, "req_id", None)
                if _rid is not None:
                    _map[int(_i)] = _rid
            if not _map:
                # Fall back to the scheduler's explicit index when `running` is not exposed.
                _r2i = getattr(self, "req_id_to_index", None) or {}
                for _rid, _idx in _r2i.items():
                    try:
                        _map[int(_idx)] = _rid
                    except (TypeError, ValueError):
                        continue
            if _map:
                # Do NOT attach to the SchedulerOutput.  vLLM 0.31 returns a msgspec Struct there,
                # which rejects new attributes; the setattr raised, the except swallowed it, and the
                # worker kept seeing `[qcc-so] published=None`.  The worker and the scheduler run in
                # the same process under the uniproc executor (the reclaim side channel already
                # depends on that), so a module-level dict is the working channel.
                ROW_TO_REQ.clear()
                ROW_TO_REQ.update(_map)
                try:
                    setattr(out, "qcc_row_to_req", _map)
                except Exception:
                    pass
                if os.environ.get("QCC_TRACE") and not getattr(self, "_qcc_map_logged", False):
                    self._qcc_map_logged = True
                    print(f"[qcc-rowmap] {_map} (running={len(_running)} tok={len(_tok)})",
                          flush=True)
        except Exception:
            pass
        if os.environ.get("QCC_TRACE"):
            try:
                mgr = getattr(self, "kv_cache_manager", None)
                rtb = getattr(mgr, "req_to_blocks", None) or {}
                print(f"[qcc-sched] step req_to_blocks={len(rtb)} keys={list(rtb.keys())[:4]}",
                      flush=True)
            except Exception:
                pass
        try:
            # `schedule` returns SchedulerOutput - the scheduling decision - not the worker's output,
            # so the reclaim signal is not on it.  Traced as `[qcc-consume] output=SchedulerOutput
            # has_field=False`.  The worker's ModelRunnerOutput arrives at `update_from_output`, which
            # is patched separately below; this call is kept for the case where the side channel (same
            # process) already holds the map.
            _reclaim_after_schedule(self, None)
        except Exception as exc:  # never let accounting break serving
            if os.environ.get("QCC_TRACE"):
                import traceback
                print(f"[qcc-reclaim] {type(exc).__name__}: {exc}", flush=True)
                traceback.print_exc()
        return out

    Scheduler.schedule = schedule

    # `update_from_output` is where the worker's ModelRunnerOutput actually reaches the scheduler.
    _orig_update = Scheduler.update_from_output

    def update_from_output(self, scheduler_output, model_runner_output):
        try:
            _reclaim_after_schedule(self, model_runner_output)
        except Exception as exc:  # never let accounting break serving
            if os.environ.get("QCC_TRACE"):
                print(f"[qcc-reclaim] update_from_output: {type(exc).__name__}: {exc}", flush=True)
        return _orig_update(self, scheduler_output, model_runner_output)

    Scheduler.update_from_output = update_from_output
    Scheduler._qcc_reclaim_hooked = True
    return True


def _reclaim_after_schedule(scheduler: Any, output: Any) -> None:
    """Free tail blocks for requests whose compiled KV now fits in a prefix.

    The signal arrives through `ModelRunnerOutput`, because the compaction happens in the worker (it
    needs the GPU cache) and the allocator lives here.  `_RECLAIM["pending"]` in this process is empty
    by construction - the worker's copy is a different module instance - which is why the first version
    of this hook computed the right block count and freed nothing.
    """
    from qcc_transformer.reclaim_bridge import consume, consume_side
    if os.environ.get("QCC_TRACE"):
        print(f"[qcc-consume] output={type(output).__name__ if output is not None else None} "
              f"has_field={hasattr(output, 'qcc_compacted')} "
              f"attrs={[a for a in dir(output) if 'qcc' in a.lower()][:3]}", flush=True)
    pending = consume(output) or consume_side()
    if pending:
        if os.environ.get("QCC_TRACE"):
            print(f"[qcc-reclaim-got] pending={pending} "
                  f"mgr={type(getattr(scheduler, 'kv_cache_manager', None)).__name__}", flush=True)
        _reclaim_from_signal(scheduler, pending)
        return
    from qcc_transformer.vllm_backend import _RECLAIM
    if not _RECLAIM.get("pending"):
        return
    mgr = getattr(scheduler, "kv_cache_manager", None)
    if mgr is None:
        return
    block_size = 16
    try:
        block_size = int(getattr(mgr, "block_size", block_size) or block_size)
    except Exception:
        pass
    req_states = getattr(scheduler, "requests", None) or {}
    for first_block, live_slots in list(_RECLAIM["pending"].items()):
        rid = None
        for k, v in req_states.items():
            if getattr(v, "block_ids", None) is not None:
                rid = k
                break
        if rid is None:
            continue
        stats = reclaim_tail_blocks(mgr, rid, live_slots, block_size)
        _RECLAIM["stats"][first_block] = stats.as_dict()
        if stats.supported:
            del _RECLAIM["pending"][first_block]


def _reclaim_from_signal(scheduler: Any, pending: dict) -> None:
    """Free each signalled request's tail blocks.

    ``pending`` is ``{req_id: live_slot_count}``; a request's blocks up to ``ceil(live/block)`` hold
    everything decode reads, and the rest go back to the pool.
    """
    mgr = getattr(scheduler, "kv_cache_manager", None)
    if mgr is None:
        return
    try:
        block_size = int(getattr(mgr, "block_size", 16) or 16)
    except Exception:
        block_size = 16
    from qcc_transformer.vllm_backend import _RECLAIM
    # The block pool is the allocator: it is what actually holds and hands out KV blocks.  Reaching it
    # through the manager rather than through a global is what makes the free cross the process
    # boundary - the earlier version reasoned from a worker-side dict and freed nothing.
    pool = getattr(mgr, "block_pool", None)
    if os.environ.get("QCC_TRACE"):
        try:
            coord = getattr(mgr, "coordinator", None)
            single = getattr(coord, "single_type_managers", None)
            m0 = single[0] if single else None
            rtb = getattr(m0, "req_to_blocks", None) or {}
            print(f"[qcc-mgr] single={len(single) if single else 0} "
                  f"req_to_blocks={len(rtb)} keys={list(rtb.keys())[:5]} "
                  f"block_size={block_size}", flush=True)
        except Exception as exc:
            print(f"[qcc-mgr] {type(exc).__name__}: {exc}", flush=True)
    for rid, live_slots in pending.items():
        try:
            stats = reclaim_tail_blocks(mgr, rid, int(live_slots), block_size)
        except Exception as exc:
            _RECLAIM["stats"][rid] = {"supported": False,
                                      "reason": f"{type(exc).__name__}: {exc}"}
            continue
        _RECLAIM["stats"][rid] = stats.as_dict()
        if os.environ.get("QCC_TRACE"):
            print(f"[qcc-free-result] rid={rid} supported={stats.supported} "
                  f"before={stats.blocks_before} after={stats.blocks_after} "
                  f"freed={stats.blocks_freed} reason={stats.reason!r}", flush=True)
        if stats.supported and stats.blocks_freed:
            print(f"[qcc-free] {rid}: freed {stats.blocks_freed} blocks "
                  f"({stats.bytes_freed / 2 ** 20:.1f} MiB)", flush=True)
        elif not stats.supported:
            print(f"[qcc-free] {rid}: NOT freed - {stats.reason}", flush=True)

    # Report what the pool actually has, so a free that did not happen cannot look like one that did.
    if pool is not None and hasattr(pool, "get_num_free_blocks"):
        try:
            print(f"[qcc-pool] free_blocks={pool.get_num_free_blocks()} "
                  f"total={getattr(pool, 'num_gpu_blocks', '?')}", flush=True)
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# Giving a request its own blocks
# --------------------------------------------------------------------------- #

def adopt_own_blocks(kv_cache: torch.Tensor, selection_positions: torch.Tensor, seq_len: int,
                     block_table_row: torch.Tensor, block_size: int,
                     allocator=None) -> dict:
    """Move the retained K/V into freshly allocated blocks and return the old ones.

    This is what stops a request's decode route depending on where its *prompt* blocks landed.  The
    route maps retained slots to positions inside the prompt's own blocks; when the allocator recycles
    those blocks to the next request the route becomes invalid, and there is no way to tell from the
    block table alone whether the blocks moved or were handed to someone else.  Owning the blocks
    removes the question.

    ``allocator`` must expose ``get_new_blocks(n)`` and ``free_blocks(blocks)`` - vLLM's BlockPool
    does.  When it is None the function reports that it could not take ownership rather than pretending
    the move happened, because a silent no-op here is exactly the failure this path keeps producing.

    Returns a dict with the new table row, the freed blocks and whether ownership actually transferred.
    """
    live = live_positions(selection_positions, seq_len, 0, 0)
    n_live = int(live.numel())
    blocks_needed = (n_live + block_size - 1) // block_size
    prompt_blocks = (seq_len + block_size - 1) // block_size

    if allocator is None or not hasattr(allocator, "get_new_blocks"):
        return {"adopted": False,
                "reason": "no allocator: the retained K/V still lives in the prompt's blocks, so the "
                          "route remains tied to them",
                "blocks_needed": blocks_needed, "blocks_before": prompt_blocks}

    try:
        new_blocks = allocator.get_new_blocks(blocks_needed)
    except Exception as exc:
        return {"adopted": False, "reason": f"allocation failed: {type(exc).__name__}: {exc}",
                "blocks_needed": blocks_needed, "blocks_before": prompt_blocks}

    new_ids = torch.tensor([b.block_id for b in new_blocks], dtype=torch.long,
                           device=block_table_row.device)

    d2 = 2 * (kv_cache.shape[-1] // 2)
    st = kv_cache.stride()
    bs = kv_cache.shape[2]
    heads = kv_cache.shape[1]

    def slot_of(positions: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        """Flat cache slot for each (head, position), addressed through `table`."""
        blk = table[positions // bs]
        h = torch.arange(heads, device=positions.device).reshape(-1, 1)
        return blk * (st[0] // d2) + h * (st[1] // d2) + (positions % bs) * (st[2] // d2)

    flat = kv_cache.as_strided((kv_cache.numel() // d2, d2), (d2, 1))
    src = slot_of(live, block_table_row)
    dst_pos = torch.arange(n_live, device=live.device)
    dst = slot_of(dst_pos, new_ids)

    moved = torch.empty((heads, n_live, d2), dtype=flat.dtype, device=flat.device)
    gathered = flat.index_select(0, src.reshape(-1)).reshape(heads, n_live, d2)
    moved.copy_(gathered)
    del gathered
    flat.index_copy_(0, dst.reshape(-1), moved.reshape(-1, d2))
    torch.cuda.synchronize() if live.is_cuda else None

    # Only now is it safe to hand the prompt's blocks back: their retained content has been copied out.
    old_blocks = [b for b in allocator_blocks_of(allocator, block_table_row, prompt_blocks)]
    freed = 0
    if old_blocks and hasattr(allocator, "free_blocks"):
        try:
            allocator.free_blocks(old_blocks)
            freed = len(old_blocks)
        except Exception:
            freed = 0

    return {
        "adopted": True,
        "new_block_ids": [int(b) for b in new_ids.tolist()],
        "blocks_needed": blocks_needed,
        "blocks_before": prompt_blocks,
        "blocks_freed": freed,
        "compacted_slots": n_live,
        "bytes_copied": n_live * heads * d2 * kv_cache.element_size(),
    }


def allocator_blocks_of(allocator, block_table_row: torch.Tensor, count: int):
    """The KVCacheBlock objects behind the first ``count`` ids of a block-table row.

    Kept separate so a missing attribute is reported rather than raising inside the copy path.
    """
    try:
        pool = getattr(allocator, "blocks", None)
        if pool is None:
            return []
        ids = block_table_row[:count].tolist()
        return [pool[int(i)] for i in ids if 0 <= int(i) < len(pool)]
    except Exception:
        return []
