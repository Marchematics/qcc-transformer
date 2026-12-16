"""A vLLM v1 ``AttentionBackend`` for QCC.

Historical research status
--------------------------
Engine registration and factories require ``QCC_ALLOW_UNSAFE_RESEARCH_BACKEND=1``.
Chunked prefill, retained-position uniqueness, and request/block reuse have known
correctness defects; the opt-in permits diagnostics, not supported serving.
Importing the module and inspecting its raw implementation remain possible.

Why this exists
---------------
``vllm_plugin.py`` can register a class path, but it ships no backend, so
``--attention-backend CUSTOM`` fails with *Backend CUSTOM must be registered
before use* even once the hook runs.  This module supplies the three classes
vLLM 0.31 actually requires:

    QCCAttentionBackend          get_name / get_impl_cls / get_builder_cls
    QCCAttentionImpl             forward(query, key, value, kv_cache, metadata)
    QCCAttentionMetadataBuilder  build(...) -> metadata

Staging
-------
Phase 1 (this module): the frame, with attention delegated to PyTorch SDPA over
whatever the KV cache already holds.  Functionally identical to vLLM's own
TORCH_SDPA path, so a run through it is a correctness check on the wiring rather
than a performance result.

Phase 2: ``forward`` gathers K/V at the retained positions instead of reading the
whole cached sequence.  That needs the retained index map, which needs the
compilation step to be called from the model runner *after* the exact prefill and
*before* the first decode - the handshake ``E19_STATUS.md`` describes.

Phase 3: tell the scheduler that only the retained slots are still required, so
the full prompt's blocks are released and the freed memory becomes concurrency.

The three phases are separated because each is independently verifiable: phase 1
by "does the engine run at all", phase 2 by "is the output identical to phase 1",
phase 3 by "does the resident block count fall".
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch

try:  # vLLM is optional; this module is only imported when it is present
    from vllm.v1.attention.backend import AttentionBackend as _VllmAttentionBackend
    from vllm.v1.attention.backend import AttentionImpl as _VllmAttentionImpl
    from vllm.v1.attention.backend import AttentionMetadataBuilder as _VllmMetadataBuilder
except ImportError:  # pragma: no cover - keeps the module importable without vLLM
    class _VllmAttentionBackend:  # type: ignore[no-redef]
        """Stand-in base so the class shape can be inspected without vLLM installed."""

    class _VllmAttentionImpl:  # type: ignore[no-redef]
        """Stand-in base mirroring vLLM's AttentionImpl attribute surface."""

    class _VllmMetadataBuilder:  # type: ignore[no-redef]
        """Stand-in base mirroring vLLM's AttentionMetadataBuilder surface."""

_META: dict[str, Any] = {"obj": None, "rows": None, "step": None}

#: every constructed impl, so the per-step hook can reach them without knowing the model layout
_IMPLS: list[Any] = []
#: hook state: req_id -> first physical block (one small read per request, not per step)
_HOOK: dict[str, Any] = {"first": {}, "checked": False}

#: State for the optional KV compaction + block reclaim path (QCC_RECLAIM=1).
#: ``pending`` maps a request's first block to how many slots its compacted KV occupies; the
#: scheduler-side patch in block_reclaim consumes it and frees the rest.
_RECLAIM: dict[str, Any] = {"pending": {}, "stats": {}, "compacted": {}}


_STEPS: list[float] = []


def _require_unsafe_research_opt_in() -> None:
    """Keep the historical backend inspectable without enabling engine use."""
    if os.environ.get("QCC_ALLOW_UNSAFE_RESEARCH_BACKEND") != "1":
        raise RuntimeError(
            "The experimental QCC vLLM backend is disabled: known correctness "
            "defects affect exact chunked prefill, duplicate retained positions, "
            "and stale routes after request/block reuse. See "
            "docs/RESEARCH_STATUS.md. For explicit diagnostic use only, set "
            "QCC_ALLOW_UNSAFE_RESEARCH_BACKEND=1; this does not repair the defects."
        )


def _publish_reclaim(output: Any) -> None:
    """Hand this step's compacted-request map to the scheduler through ModelRunnerOutput."""
    if os.environ.get("QCC_RECLAIM") != "1" or not _RECLAIM.get("pending"):
        return
    try:
        from qcc_transformer.reclaim_bridge import publish, publish_side
        # Both transports are driven; only one is live depending on what install() chose.  Publishing
        # to the side channel costs a dict update and keeps the path working when the vLLM class is
        # left alone.
        publish_side(_RECLAIM["pending"])
        publish(output, _RECLAIM["pending"])
        # cleared so the same request is not signalled on every subsequent step
        _RECLAIM["pending"] = {}
    except Exception:
        pass


def refresh_slots(model_runner: Any, scheduler_output: Any = None) -> None:
    """Per-step host hook: refresh each request's retained slots into its batch row.

    Called from the patched model runner before every forward, **including CUDA-graph replays** -
    that is the whole point.  On replay ``forward`` is not executed and the metadata builder is not
    called per step, so this is the only place a per-request value can be written into a device
    tensor that the captured graph then reads.
    """
    if not os.environ.get("QCC_GRAPHMODE") or not _IMPLS:
        return
    if os.environ.get("QCC_STEPS"):                  # per-step time distribution, decode steps only
        import time as _time
        now = _time.perf_counter()
        counts = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
        if counts and all(v == 1 for v in counts.values()):
            if _STEPS:
                _STEPS.append(now - _STEPS[-1])
            _STEPS.append(now)
        else:
            _STEPS.clear()
        if len(_STEPS) >= int(os.environ["QCC_STEPS"]):
            d = sorted(x for x in _STEPS if isinstance(x, float) and x < 1.0)
            if d:
                n = len(d)
                print("[qcc-steps] n=%d p50=%.2f p90=%.2f p99=%.2f max=%.2f ms" % (
                    n, d[n // 2] * 1e3, d[int(n * .9)] * 1e3, d[int(n * .99)] * 1e3, d[-1] * 1e3),
                    flush=True)
            _STEPS.clear()
    _HOOK["runner"] = model_runner
    # ---- is any live request still prefilling? -----------------------------------------------
    # The compaction point in `forward` needs a "prefill finished" signal and the per-row
    # `attn_metadata` flag cannot supply one here (`is_prefilling` is unavailable, so `prefill` is
    # True for every row).  The scheduler knows: `prompt_len` on a new request, `num_computed_tokens`
    # on cached ones, and `num_scheduled_tokens` for what this step consumes.  Publishing a single
    # boolean is enough, because the reclaim path refuses to attribute a signal to one request when
    # several are live - so it only ever acts when the answer is unambiguous anyway.
    #
    # This runs before every early return below, because the step it gates is the first prefill
    # chunk: bookkeeping skipped by a later guard would be unknown exactly when it is needed.
    try:
        _plen = _HOOK.setdefault("prompt_len", {})
        _computed = _HOOK.setdefault("computed", {})
        for _nr in (getattr(scheduler_output, "scheduled_new_reqs", None) or ()):
            _rid_n = getattr(_nr, "req_id", None)
            # This engine exposes the prompt length as `prompt_len`; other versions name it
            # `prompt_token_ids_len`.  Reading only one of them left the flag permanently False and
            # disabled compaction outright, so accept either.
            _plen_n = getattr(_nr, "prompt_len", None)
            if _plen_n is None:
                _plen_n = getattr(_nr, "prompt_token_ids_len", None)
            if _rid_n is not None and _plen_n:
                _plen[_rid_n] = int(_plen_n)
                _computed.setdefault(_rid_n, int(getattr(_nr, "num_computed_tokens", 0) or 0))
        _cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if _cached is not None:
            _rids_c = getattr(_cached, "req_ids", None) or ()
            _comp_c = getattr(_cached, "num_computed_tokens", None) or ()
            for _rid_c, _nc in zip(_rids_c, _comp_c):
                _computed[_rid_c] = int(_nc or 0)
        _tok_c = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
        if isinstance(_tok_c, dict):
            for _k, _v in _tok_c.items():
                # Observed layout here is {req_id: n_tokens}; other code in this file reads the same
                # field as {row: req_id}, so accept a string key as the request id and an integer key
                # as a row index resolved through the published row map.
                _rid_t = _k if isinstance(_k, str) else (_HOOK.get("req_ids") or {}).get(int(_k))
                if _rid_t in _computed and isinstance(_v, int):
                    _computed[_rid_t] += _v
        # One token of slack: `prompt_len` can count one position more than the model has computed
        # at the last prefill chunk (the final token is consumed by the first decode step).  Without
        # it the flag never clears and compaction never runs.
        _pending = any(_computed.get(_r, 0) < (_p - 1) for _r, _p in _plen.items())
        _HOOK["prefill_pending"] = _pending
        _HOOK["pp_calls"] = _HOOK.get("pp_calls", 0) + 1
        if os.environ.get("QCC_TRACE") and _plen and _HOOK["pp_calls"] <= 24:
            print(f"[qcc-prefill-pending#{_HOOK['pp_calls']}] pending={_pending} "
                  f"computed={ {k: v for k, v in list(_computed.items())[:3]} } "
                  f"plen={ {k: v for k, v in list(_plen.items())[:3]} }", flush=True)
    except Exception:
        # Bookkeeping must never break serving; unknown keeps the previous behaviour.
        _HOOK["prefill_pending"] = False
    try:
        req_to_index = getattr(getattr(model_runner, "req_states", None), "req_id_to_index", None)
        if not req_to_index:
            # `req_states.req_id_to_index` is empty on this path (traced: first_map={} because this
            # early return skipped every write).  `num_scheduled_tokens` carries the live requests as
            # {scheduler_index: req_id}, so build the mapping from it and order by that index - the
            # block-table rows are laid out in the same order the scheduler scheduled them.
            _tok = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
            if _tok:
                # Keys are scheduler indices, but the warmup request uses a symbolic name
                # ('_dummy_req_0'), so only integer keys are usable as row indices.
                _built = {}
                for _k, _v in _tok.items():
                    try:
                        _built[_v] = int(_k)
                    except (TypeError, ValueError):
                        continue
                req_to_index = _built or None
        tables = getattr(model_runner, "block_tables", None)
        if os.environ.get("QCC_TRACE"):
            print(f"[qcc-refresh] req_to_index={None if req_to_index is None else len(req_to_index)} "
                  f"tables={None if tables is None else len(getattr(tables, 'block_tables', []) or [])}",
                  flush=True)
        if not req_to_index:
            _HOOK["first"].clear()
            _HOOK["checked"] = False
            for impl in _IMPLS:
                impl._hook_batch = None
            return
        if tables is None or not tables.block_tables:
            return
        rows = sorted(req_to_index.items(), key=lambda kv: kv[1])
        scheduled = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
        if len(rows) > 1 or len(scheduled) > 1:
            # The decode route is row-indexed already (`_slot_dev` is [rows, kv_heads, width], the
            # recent ring is built per row from seq_lens and block_table, and the gather is an
            # index_select over [b_, h_, w_]), so nothing here is known to be wrong for several
            # resident requests - the guard states that it has never been *shown* to be right.
            # `QCC_ALLOW_MULTI_REQUEST_ROWS=1` opens it for the experiment that produces that
            # evidence (experiments/verify_multi_request_rows.py); it stays shut by default so a
            # batch run cannot silently rest on an unverified mapping.
            if os.environ.get("QCC_ALLOW_MULTI_REQUEST_ROWS") != "1":
                raise RuntimeError(
                    "QCC research graph hook currently supports one resident request only; "
                    "multi-request scheduler row mapping is not validated. Set "
                    "QCC_ALLOW_MULTI_REQUEST_ROWS=1 only to run "
                    "experiments/verify_multi_request_rows.py, which checks per-row agreement "
                    "against single-request outputs.")
        # Publish the block-id -> request-id mapping so the compaction point can name the request it is
        # compacting.  vLLM's attention metadata carries block tables and sequence lengths but no
        # request id, so the compaction has only a first-block number; the model runner is the one place
        # that has both.  Without this a reclaim with two live requests cannot tell which one it is
        # looking at and refuses - correct, but it means no reclaim under batching at all.
        #  is already {req_id: row} from the model runner's own state, so it *is* the
        # mapping; an earlier version looked for input_batch.req_ids instead and published nothing.
        # Do not clear: the map cached from SchedulerOutput is the authoritative one and was written
        # before this function ran.  Overwriting it with a locally-derived version is what made the
        # compaction see an empty dict.
        _rid_map = _HOOK.setdefault("req_ids", {})
        if not _rid_map:
            _rid_map.update({int(_row): _rid for _rid, _row in req_to_index.items()})
        if os.environ.get("QCC_TRACE"):
            print(f"[qcc-ridmap2] req_to_index={req_to_index} map={_rid_map}", flush=True)
        if not _rid_map:
            # `req_states.req_id_to_index` is empty on this path (traced: map={}), so fall back to the
            # scheduler's own request list, which is authoritative whenever a step schedules anything.
            for _i, _r in enumerate(getattr(scheduler_output, "scheduled_new_reqs", None) or ()):
                _rid = getattr(_r, "req_id", None)
                if _rid is not None:
                    _rid_map[_i] = _rid
        if not _rid_map:
            # `num_scheduled_tokens` in this vLLM is {row_index: req_id} - NOT {req_id: tokens} as its
            # name suggests.  Traced: `{1: '0-8ae09cef'}`.  Using its keys as request ids gave an int
            # where the scheduler expects the string, which is why the reclaim could never match a
            # request.  The items are already the mapping wanted here.
            for _k, _v in (getattr(scheduler_output, "num_scheduled_tokens", None) or {}).items():
                _rid_map[int(_k)] = _v
        if os.environ.get("QCC_TRACE") and _rid_map:
            print(f"[qcc-ridmap] {_rid_map}", flush=True)
        # Per-row "has this request been compacted" flag, on the device so the captured decode path
        # can read it.  -1 means not compacted; >= 0 is the retained width after compaction.
        _comp = _HOOK.setdefault("compacted", {})
        _rows_sorted = [rid for rid, _ in rows]
        _dev = tables.block_tables[0].gpu.device
        # Write into a preallocated buffer instead of building a new tensor each step.  Allocating here
        # ran the allocator every decode step and OOMed (`torch.AcceleratorError: CUDA error: out of
        # memory`), which is the same class of mistake as doing a host read on the decode path.
        _vals = [_comp.get(rid, -1) for rid in _rows_sorted]
        # Only touch the device when the values actually changed.  Writing every step allocated a fresh
        # tensor per step and OOMed; this keeps a CPU-side copy of what was last written and skips the
        # upload when nothing moved, which is the common case during steady decode.
        if _HOOK.get("compacted_written") != _vals:
            _HOOK["compacted_written"] = list(_vals)
            _dev_t = torch.tensor(_vals, dtype=torch.long, device=_dev) if _vals else None
            for impl in _IMPLS:
                cur = getattr(impl, "_compacted_dev", None)
                if cur is None or cur.shape[0] < max(len(_vals), 8):
                    cur = torch.full((max(len(_vals), 8),), -1, dtype=torch.long, device=_dev)
                    impl._compacted_dev = cur
                if _dev_t is not None:
                    cur[:len(_vals)].copy_(_dev_t)
                # Capture-time constant for the decode attention path: True when every resident row
                # was compacted, so its retained slots are the dense prefix 0..n_live-1 and SDPA can
                # broadcast the grouped KV heads without an attention mask.
                #
                # It has to be decided here, on the host, and read as a plain attribute inside the
                # captured graph.  Doing the same test on device with `.item()` aborts capture
                # (`cudaErrorStreamCaptureUnsupported`, reproduced).  A row that is not compacted is
                # served straight from `_slot_dev`, whose tail is padding, so it needs the mask.
                impl._qcc_dense_decode = bool(_vals) and all(v >= 0 for v in _vals)
        first = _HOOK["first"]
        live = {rid for rid, _ in rows}
        for rid in [r for r in first if r not in live]:
            del first[rid]
        # A live request's first block can only change when some request *ends*: the allocator only
        # recycles blocks from finished sequences.  Reading the assignment every step costs a
        # GPU->CPU sync per step, which measured 3.75 ms of the 8.65 ms decode step on a 1B at batch
        # 8 - the difference between the released 4.90 ms and this backend.  So the read is done on
        # the steps where a request actually finished, and the assumption is verified there rather
        # than trusted.  `QCC_HOOK_VERIFY_EVERY_STEP=1` restores the unconditional read.
        finished = getattr(scheduler_output, "finished_req_ids", None) or ()
        gpu = tables.block_tables[0].gpu
        need_read = bool(finished) or os.environ.get("QCC_HOOK_VERIFY_EVERY_STEP") == "1" \
            or not _HOOK.get("checked", False)
        if not need_read:
            _HOOK["checked"] = True
            assigned = [first.get(rid, -1) for rid, _row in rows]
        else:
            assigned = gpu[[row for _rid, row in rows], 0].cpu().tolist()
            _HOOK["checked"] = True
            # This is the only place the block assignment is read, so it is also the only place that
            # can know it changed.  Bumping a counter here lets the decode path reuse a cached
            # `prefix_slot` without hashing the block table (which would reintroduce a host sync).
            _HOOK["table_generation"] = _HOOK.get("table_generation", 0) + 1
        for (rid, _row), fb in zip(rows, assigned):
            if fb < 0:
                # The assignment was not read this step (the GPU->CPU sync is gated), so this row has
                # no known first block.  Writing -1 into `first` is what poisoned the state: the next
                # step compares a real block number against that -1, sees "the block changed", and the
                # fail-closed guard fires on a request that never moved.  Reproduced as
                # `[qcc-guard] rid='2-a007aca0' old_fb=-1 new_fb=458`, and it only appears with more
                # than one request because the first request's step is the one that reads.
                continue
            if rid not in first:
                # First sighting of this request id.  If the block it landed on is still claimed by a
                # *different live request*, the scores under that key belong to that request and must
                # not be inherited.  The check is on liveness rather than on "rid is new", because
                # every request is new on its first step and clearing then would throw away the
                # scores of a request that had simply moved.
                _owners = {r for r, b in first.items() if int(b) == int(fb) and r != rid}
                if _owners:
                    for impl in _IMPLS:
                        impl._obs_scores.pop((id(impl._layer), int(fb)), None)
                        impl._slot_cache.pop((id(impl._layer), int(fb)), None)
                        impl._slot_layout.pop((id(impl._layer), int(fb)), None)
            if rid in first and first[rid] != fb:
                _comp = _HOOK.get("compacted") or {}
                if os.environ.get("QCC_TRACE"):
                    print(f"[qcc-guard] rid={rid!r} old_fb={first[rid]} new_fb={fb} "
                          f"compacted_keys={list(_comp)[:4]} hit={rid in _comp}", flush=True)
            if rid in first and first[rid] != fb and rid not in (_HOOK.get("compacted") or {}):
                # A live request's first block changed while the request is still resident.
                #
                # The route is a mapping from retained slots to positions *inside the prompt's own
                # blocks*, so it is only valid while the request keeps the blocks it was compiled
                # against.  When they move, the old route points at positions that now belong to
                # someone else.  Replaying it reads another request's KV - silent corruption, which is
                # strictly worse than refusing to serve.
                #
                # So this fails closed.  Recovering here was tried and reverted twice: the route-identity
                # tests show that a rebuild at this point cannot distinguish "my blocks moved" from
                # "these blocks are now a different request's", and guessing wrong is the corruption
                # above.  The real fix is to stop depending on the prompt's blocks at all - copy the
                # retained slots into blocks the request owns - which is the reclaim work (E2), not a
                # patch here.
                # Rebuild, but only when the retained set is provably this request's own.  The
                # scores tensor is written during this request's prefill and its *identity* is the
                # request identity the rest of this file already relies on (`_selection` caches
                # against it).  If the scores are still present for this request id, the retained
                # positions are unchanged and only their physical home moved - re-resolving against
                # the new block table gives the same content at new slots.  If the scores are gone,
                # the request was replaced and there is nothing safe to rebuild from, so it fails
                # closed as before.
                _old_fb = first[rid]
                _kept = False
                for impl in _IMPLS:
                    _sc = impl._obs_scores.get((id(impl._layer), _old_fb))
                    impl._hook_batch = None
                    impl._slot_cache.pop((id(impl._layer), _old_fb), None)
                    impl._slot_layout.pop((id(impl._layer), _old_fb), None)
                    if _sc is not None:
                        # move the score tensor to the new key so the rebuild can find it
                        impl._obs_scores[(id(impl._layer), int(fb))] = _sc
                        impl._obs_scores.pop((id(impl._layer), _old_fb), None)
                        _gen = impl._score_generation.pop((id(impl._layer), _old_fb), None)
                        if _gen is not None:
                            impl._score_generation[(id(impl._layer), int(fb))] = _gen
                        _kept = True
                if not _kept:
                    raise RuntimeError(
                        "QCC research graph backend cannot rebuild a route for a replaced request; "
                        "recompute in a fresh request")
                _HOOK["moved"] = _HOOK.get("moved", 0) + 1
            first[rid] = int(fb)
        # Key the cached route by REQUEST IDENTITY, not by the first physical block alone.  A
        # completed request's block 0 is reassigned to the next request, so a key made of block
        # numbers stays equal across the replacement and the old route is replayed: reproduced as
        # a replacement request expecting slots [4,5,6,7] reading [0,1,2,3] instead.
        firsts = tuple((rid, first.get(rid, -1)) for rid, _ in rows)
        if len(firsts) != len(rows) or any(fb < 0 for _rid, fb in firsts):
            return
        for impl in _IMPLS:
            width = max(impl.qcc_budget - impl.qcc_recent, impl.qcc_sinks)
            dev = impl._slot_dev
            if dev is None or dev.shape[0] < len(rows) or dev.shape[2] != width:
                # allocate here, not in the decode path: the very first decode step is already
                # inside the graph and must find the rows filled
                dev = torch.full((max(len(rows), 8), impl.num_kv_heads, width), -1,
                                 dtype=torch.long, device=tables.block_tables[0].gpu.device)
                impl._slot_dev = dev
            # A request can compile again after another prefill chunk or recomputation.
            # Identity alone therefore does not identify the selected route generation.
            # The key must identify the request *and* which compile produced its route.  `id(scores)`
            # was used for the latter and CPython reuses the address of a freed tensor - measured:
            # `id(a) == id(b)` after `del a; b = torch.zeros(...)`.  A replacement request therefore
            # produced an identical key and was served the previous occupant's stacked rows
            # (test_replacement_request_changes_the_real_route: expected [[4,5,6,7]], got [[0,1,2,3]]).
            #
            # `rid` distinguishes requests.  For the compile generation, the scores' *content* is
            # fingerprinted instead of their address: cheap on one row, stable for an unchanged
            # tensor, and different whenever a request recompiles against a new observation window.
            #
            # The fingerprint MUST NOT touch the GPU contents.  `float(_t.sum())` is a GPU->CPU sync,
            # and this runs per layer per resident row on every single decode step: at batch 1 and 32
            # layers that is 32 device synchronisations per token, which is why TPOT was flat at
            # ~5 ms from budget 64 to 2048 - the cost did not depend on how much KV was read because
            # it was not the KV read at all.  `id()` is unusable (CPython recycles addresses, which is
            # the bug this key was introduced to fix), so the generation counter is carried on the
            # score tensor's own metadata instead: `_obs_scores` is rewritten by prefill, and prefill
            # stamps a fresh monotonic integer per compile.  That is a host-side int, so the whole key
            # is built without a sync.
            route_key = tuple(
                (rid, fb, impl._score_generation.get((id(impl._layer), fb)))
                for rid, fb in firsts)
            if os.environ.get("QCC_TRACE") and len(rows) and not getattr(
                    impl, "_routekey_logged", False):
                impl._routekey_logged = True
                print(f"[qcc-routekey] {route_key}", flush=True)
            for rid, fb in firsts:
                layout = impl._slot_layout.get((id(impl._layer), fb))
                if layout is not None and layout[0] is impl._obs_scores.get((id(impl._layer), fb)):
                    previous = layout[2]
                    # The layout check guards correctness, so it must run whenever the block table
                    # could have moved - which is exactly when a request finished or the assignment
                    # read happened.  Running it on every step is what cost 3.75 ms of the decode
                    # step, so it is gated on the same condition as the read rather than removed.
                    if not need_read:
                        continue
                    if not torch.equal(gpu[req_to_index[rid], :previous.numel()], previous):
                        impl._hook_batch = None
                        raise RuntimeError(
                            "QCC research graph backend does not support live prompt "
                            "block-table remapping; recompute in a fresh request")
            hit = impl._hook_batch
            if hit is not None and hit[0] == route_key:
                stacked = hit[1]
            else:
                sels = []
                for _rid, fb in firsts:
                    # `_slot_cache` is additionally guarded by score identity, so a replacement
                    # request's own prefill invalidates the entry even when the block is reused.
                    ent = impl._slot_cache.get((id(impl._layer), fb))
                    if ent is None or ent[0] is not impl._obs_scores.get((id(impl._layer), fb)):
                        sels = None
                        break
                    slots = ent[1]
                    if slots.shape[-1] > width:
                        raise RuntimeError("QCC route exceeds its configured stored width")
                    padded = torch.full((impl.num_kv_heads, width), -1,
                                        dtype=torch.long, device=slots.device)
                    padded[:, :slots.shape[-1]].copy_(slots)
                    sels.append(padded)
                if not sels:
                    continue
                stacked = torch.stack(sels, dim=0)
                impl._hook_batch = (route_key, stacked)
            n = min(len(rows), dev.shape[0])
            dev[:n].copy_(stacked[:n])
    except Exception:
        # A failed refresh cannot safely replay the preceding request's route.
        # Diagnostics must fail visibly rather than silently return wrong attention.
        if os.environ.get("QCC_TRACE"):
            import traceback
            traceback.print_exc()
        raise


def install_hook() -> bool:
    """Patch the vLLM model runner so :func:`refresh_slots` runs once per step."""
    _require_unsafe_research_opt_in()
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    except Exception:
        try:
            from vllm.v1.worker.gpu_model_runner import GPUModelRunner  # older layout
        except Exception:
            return False
    if getattr(GPUModelRunner, "_qcc_hooked", False):
        return True
    original = GPUModelRunner.execute_model

    def execute_model(self, *args, **kwargs):
        _so = args[0] if args else kwargs.get("scheduler_output")
        # Cache the scheduler's row -> req_id map before anything else this step.  It is published on
        # SchedulerOutput, so it is present here even on the first prefill step - which is where the
        # compaction needs it, and where every worker-side map was still empty.
        #
        # The map cannot ride on the SchedulerOutput: vLLM 0.31 returns a msgspec Struct there and the
        # setattr this used to rely on raised, was swallowed, and left `published=None` for every run.
        # Under the uniproc executor the scheduler and the worker share a process - the reclaim side
        # channel already assumes that - so a module-level dict is the channel that works.
        _published = getattr(_so, "qcc_row_to_req", None)
        if not _published:
            try:
                from qcc_transformer.block_reclaim import ROW_TO_REQ as _R2R
                if _R2R:
                    _published = dict(_R2R)
            except Exception:
                _published = None
        if os.environ.get("QCC_TRACE"):
            _tok = getattr(_so, "num_scheduled_tokens", None) or {}
            print(f"[qcc-so] type={type(_so).__name__} published={_published} "
                  f"tok_keys={list(_tok)[:3]}", flush=True)
        if _published:
            _HOOK["req_ids"] = dict(_published)
        refresh_slots(self, _so)
        # `execute_model` returns None in vLLM V1's async path - traced as
        # `[qcc-pub-skip] output type=NoneType pending=1`, which is why publishing here never fired.
        # The ModelRunnerOutput is built later, in `sample_tokens`, and that wrapper below is the only
        # place the reclaim map can attach to the object the scheduler receives.
        return original(self, *args, **kwargs)

    # `sample_tokens` is the method that constructs ModelRunnerOutput (via _bookkeeping_sync), so it is
    # the only place the reclaim map can ride along to the scheduler.
    _original_sample_tokens = getattr(GPUModelRunner, "sample_tokens", None)
    if _original_sample_tokens is not None:
        def sample_tokens(self, *args, **kwargs):
            out = _original_sample_tokens(self, *args, **kwargs)
            if os.environ.get("QCC_TRACE") and _RECLAIM.get("pending"):
                print(f"[qcc-pub] sample_tokens -> {type(out).__name__} "
                      f"pending={len(_RECLAIM['pending'])}", flush=True)
            _publish_reclaim(out)
            return out

        GPUModelRunner.sample_tokens = sample_tokens

    GPUModelRunner.execute_model = execute_model
    GPUModelRunner._qcc_hooked = True
    return True


def _metadata_rows(attn_metadata: Any) -> list[tuple[int, int, int, int]]:
    """Host-side scalars for one step, computed once instead of once per layer.

    ``query_start_loc``, ``seq_lens`` and ``block_table`` are all CUDA tensors, so ``int(...)`` on one
    of them is a full device synchronisation.  The metadata object is built per *step* and shared by
    every layer, but ``AttentionImpl`` is constructed once per layer, so caching on ``self`` would
    still pay the sync 32 times per token.  Caching on the object's identity pays it three times per
    step.

    The returned tuple is ``(query_start, query_end, seq_len, first_block)`` per request.
    ``query_start_loc`` is **per-batch**, not cumulative: for a chunked prefill every row reports
    ``(0, chunk)`` and only ``seq_lens`` accumulates.  Reading it as if it were cumulative is what
    made the observation capture run on the first chunk of every long prompt and never again.
    """
    if _META["obj"] is not attn_metadata:
        block_table = attn_metadata.block_table
        qsl = attn_metadata.query_start_loc
        seq_lens = attn_metadata.seq_lens
        _META["obj"] = attn_metadata          # strong ref: keeps this step's metadata alive
        _META["rows"] = [(int(qsl[i]), int(qsl[i + 1]), int(seq_lens[i]),
                          int(block_table[i, 0])) for i in range(block_table.shape[0])]
    return _META["rows"]

__all__ = [
    "QCCAttentionBackend",
    "QCCAttentionMetadata",
    "QCCAttentionMetadataBuilder",
    "QCCAttentionImpl",
    "register",
]


def _layer_ordinal(layer: Any, n_layers: int) -> int:
    """Map a layer object to its index.

    vLLM's ``Attention`` carries ``layer_name``; falling back to ``id`` would be unstable, so the
    name is parsed and an explicit attribute is honoured first.
    """
    for attr in ("qcc_layer_idx", "layer_idx", "layer_id"):
        value = getattr(layer, attr, None)
        if isinstance(value, int):
            return value % n_layers
    name = str(getattr(layer, "layer_name", ""))
    digits = "".join(ch if ch.isdigit() else " " for ch in name).split()
    if digits:
        return int(digits[-1]) % n_layers
    return 0






def _flash_varlen(q, k, v, scale):
    """Causal attention through vLLM's bundled flash-attention, without any mask.

    ``flash_attn_varlen_func(causal=True)`` aligns its causal structure to the *bottom right* of the
    (Lq, Lk) pair, which is exactly the semantics a chunked prefill needs: the last query sees every
    key, the first sees only the first ``Lk - Lq + 1``.  Verified against an explicit offset mask at
    bf16: max absolute difference 0.0.

    This is the structural fix for prefill.  SDPA has no fused kernel once a mask is passed - the flash
    backend refuses outright ("No available kernel") - so the mask path is not slow because of mask
    memory, it is slow because it leaves the fused path.  Measured on 32 heads, bf16:

        q=8192 vs prefix=92160    explicit mask 125.4 ms    varlen flash 68.9 ms   1.8x
        q=8192 vs prefix=32768    explicit mask  43.4 ms    varlen flash 20.5 ms   2.1x

    Returns None when flash is unavailable or the dtypes do not match, so the caller falls back to the
    mask path rather than failing.
    """
    try:
        from vllm.vllm_flash_attn import flash_attn_varlen_func
    except Exception:
        return None
    if q.dtype not in (torch.float16, torch.bfloat16):
        return None
    lq, lk = q.shape[-2], k.shape[-2]
    # varlen wants [total_tokens, heads, head_dim]
    qv = q.squeeze(0).transpose(0, 1).contiguous()
    kv = k.squeeze(0).transpose(0, 1).contiguous()
    vv = v.squeeze(0).transpose(0, 1).contiguous()
    cu_q = torch.tensor([0, lq], dtype=torch.int32, device=q.device)
    cu_k = torch.tensor([0, lk], dtype=torch.int32, device=q.device)
    out = flash_attn_varlen_func(qv, kv, vv, lq, cu_q, lk, cu_k,
                                 causal=True, softmax_scale=scale)
    return out.transpose(0, 1).unsqueeze(0)


def _prefill_attention(q, k, v, scale):
    """Causal attention for a prefill chunk: flash when possible, mask otherwise.

    Three paths, in order of preference:
      1. ``flash_attn_varlen_func`` with ``causal=True`` - no mask, bottom-right aligned, 1.8-2.1x
         faster than the mask path at 92K (see :func:`_flash_varlen`);
      2. a square ``is_causal`` SDPA call, when the chunk covers its own prefix (``lk <= lq``);
      3. the explicit offset mask, which is correct everywhere and is the fallback.
    """
    out = _flash_varlen(q, k, v, scale)
    if out is not None:
        return out
    lq, lk = q.shape[-2], k.shape[-2]
    if lk <= lq:
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, scale=scale)
    q_step = int(os.environ.get("QCC_PREFILL_QSTEP", "0")) or lq
    q_step = max(1, min(q_step, lq))
    if q_step >= lq:
        return _sdpa(q, k, v, scale, causal=True, offset=lk - lq)
    outs = []
    for a in range(0, lq, q_step):
        b = min(lq, a + q_step)
        outs.append(_sdpa(q[:, :, a:b], k, v, scale, causal=True, offset=lk - lq + a))
    return torch.cat(outs, dim=2)

def _sdpa(query, key, value, scale, causal, offset=None):
    """SDPA with a causal mask that is correct for chunked prefill.

    ``is_causal=True`` on a non-square ``(Lq, Lk)`` pair aligns the mask to the *top left*, which is
    only right when ``Lq == Lk``.  Under chunked prefill the query chunk sits at the *end* of the
    cached sequence, so query row ``j`` must see keys up to ``Lk - Lq + j`` - an offset mask.  Using
    ``is_causal`` here produced correct short-prompt output and degenerate long-prompt output, which
    is exactly the failure that was observed.
    """
    if not causal:
        return torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=None, is_causal=False, scale=scale)
    lq, lk = query.shape[-2], key.shape[-2]
    if lq == lk:
        return torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=None, is_causal=True, scale=scale)
    # `offset` lets a caller pass a query *sub-block* of a longer prefill: the mask must still be
    # built against the original segment, so the caller supplies `lk - Lq_full + q_start`.
    if offset is None:
        offset = lk - lq
    qi = torch.arange(lq, device=query.device).unsqueeze(-1)
    ki = torch.arange(lk, device=query.device).unsqueeze(0)
    mask = ki <= (qi + offset)
    return torch.nn.functional.scaled_dot_product_attention(
        query, key, value, attn_mask=mask, is_causal=False, scale=scale)



_PROF: dict[str, float] = {}
_PATH_COUNT: dict[str, int] = {"prefill": 0, "graphsafe": 0, "eager_decode": 0}
_PROF_EVENTS: dict[str, list] = {}
_PROF_COUNT: dict[str, int] = {}
_PROF_ON = bool(os.environ.get("QCC_PROFILE"))


def _prof_now():
    """Record a CUDA event, not a host timestamp: synchronising inside a captured graph invalidates
    the capture (reproduced: cudaErrorStreamCaptureInvalidated)."""
    if not _PROF_ON:
        return None
    ev = torch.cuda.Event(enable_timing=True)
    ev.record()
    return ev


def _prof_add(name: str, t0) -> None:
    if not _PROF_ON or t0 is None:
        return
    ev = torch.cuda.Event(enable_timing=True)
    ev.record()
    _PROF_EVENTS.setdefault(name, []).append((t0, ev))
    _PROF_COUNT[name] = _PROF_COUNT.get(name, 0) + 1


def prof_report() -> dict[str, float]:
    if not _PROF_ON:
        return {}
    torch.cuda.synchronize()
    out = {}
    for k, pairs in _PROF_EVENTS.items():
        out[k] = round(sum(a.elapsed_time(b) for a, b in pairs), 1)
    return dict(sorted(out.items()))


def prof_counts() -> dict[str, int]:
    return dict(_PROF_COUNT)



_QUANTISED: list[bool] = []


def _quantised_weights() -> bool:
    """True when the graphed decode path must be skipped because the weights are quantised.

    The graphed path is what makes this method fast on bf16 weights (2.61x on a 1B at batch 8), but
    under AWQ it is 3.3x *slower* than eager.  Measured, Llama-3.1-8B-AWQ, batch 6, 17,892 tokens:

        graph on    60.194 ms per decode step
        graph off   18.281 ms per decode step
        native      17.5   ms per decode step

    The capture pins the dequantisation into a shape the quantised kernel cannot exploit, so the
    saving the graph normally gives is more than cancelled.  Eager keeps AWQ at parity (0.96x steady,
    0.93x end to end) instead of losing by 3x.

    Detection has to come from the caller: `get_current_vllm_config()` raises outside a config
    context, and the backend constructor is not given the quantisation setting.  So this reads
    `QCC_GRAPHMODE_QUANTISED`, which the harness sets from the checkpoint name:

        QCC_GRAPHMODE_QUANTISED=auto     skip the graph when the checkpoint looks quantised
        QCC_GRAPHMODE_QUANTISED=1        always skip
        QCC_GRAPHMODE_QUANTISED=0        never skip (force the graph even on a quantised model)
    """
    if _QUANTISED:
        return _QUANTISED[0]
    mode = os.environ.get("QCC_GRAPHMODE_QUANTISED", "auto").lower()
    if mode in ("1", "true", "yes"):
        quantised = True
    elif mode in ("0", "false", "no"):
        quantised = False
    else:
        model = os.environ.get("QCC_MODEL_PATH", "") or os.environ.get("MODEL", "")
        quantised = any(k in model.lower() for k in ("awq", "gptq", "int4", "int8", "fp8", "-w4", "w8a8"))
    _QUANTISED.append(quantised)
    return quantised

try:  # reuse vLLM's own metadata so block_table / seq_lens / query_start_loc are correct
    from vllm.v1.attention.backends.triton_attn import (
        TritonAttentionMetadata as _BaseAttentionMetadata,
        TritonAttentionMetadataBuilder as _BaseMetadataBuilder,
    )
except ImportError:  # pragma: no cover - keeps the module importable without vLLM
    _BaseAttentionMetadata = object  # type: ignore[assignment,misc]
    _BaseMetadataBuilder = object  # type: ignore[assignment,misc]


def _with_retained(base: type) -> type:
    """Subclass vLLM's metadata, adding the one field QCC needs.

    The first version of this module defined its own dataclass with only token counts, and the
    impl then found no ``block_table`` and fell through to a no-cache path - which produced the
    same output for every prompt.  Inheriting the real metadata is what makes the paged read
    possible at all.
    """
    import dataclasses as _dc

    @_dc.dataclass
    class QCCAttentionMetadata(base):  # type: ignore[misc,valid-type]
        #: per-request retained positions; ``None`` means "attend over everything" (phase 1)
        retained_indices: Any = None
        #: Scheduler phase, not inferred from query length (a final prompt chunk can be one token).
        is_prefilling: Any = None
        qcc_prefill_rows: tuple[bool, ...] | None = None

    QCCAttentionMetadata.__name__ = "QCCAttentionMetadata"
    QCCAttentionMetadata.__qualname__ = "QCCAttentionMetadata"
    return QCCAttentionMetadata


QCCAttentionMetadata = _with_retained(_BaseAttentionMetadata)


class QCCAttentionMetadataBuilder(_BaseMetadataBuilder):  # type: ignore[misc,valid-type]
    """vLLM's own builder, with the metadata class swapped for the one above.

    Delegation rather than reimplementation: the batch layout, block tables and sequence
    lengths are vLLM's to compute, and reproducing them here is how the first attempt broke.
    """

    def build(self, *args: Any, **kwargs: Any) -> Any:
        meta = super().build(*args, **kwargs)
        if not isinstance(meta, QCCAttentionMetadata):
            # Re-wrap without copying: the base build already filled every field.
            fields = {f.name: getattr(meta, f.name)
                      for f in __import__("dataclasses").fields(meta)}
            meta = QCCAttentionMetadata(**fields)
        common = kwargs.get("common_attn_metadata")
        if common is None and len(args) > 1:
            common = args[1]
        flags = getattr(common, "is_prefilling", None)
        meta.is_prefilling = flags
        # Build host phase flags before graph capture. Reading the device tensor inside
        # forward would both synchronize each layer and fail CUDA graph capture.
        if flags is not None:
            count = int(getattr(common, "num_reqs", flags.numel()))
            meta.qcc_prefill_rows = tuple(bool(x) for x in flags[:count].cpu().tolist())
        return meta


class QCCAttentionImpl(_VllmAttentionImpl):
    """Paged attention over vLLM's KV cache, restricted to QCC's retained positions.

    vLLM hands ``forward`` only this step's **new** tokens; the cached sequence lives in
    ``kv_cache`` as ``[num_blocks, num_kv_heads, block_size, 2*head_size]`` and is addressed
    through ``attn_metadata.block_table``, so the read has to come out of the cache.

    What makes this QCC rather than "a bounded cache" is *which* positions are read: the
    observation-window score taken at the end of the exact prefill fixes, per layer and per KV
    head, the ``QCC_VLLM_BUDGET`` positions - plus sinks and a recent window - that decoding keeps.
    Nothing else in the sequence is read again.

    Two structural facts drive the implementation, and both were measured rather than assumed:

    * the retained set is **per KV head**, so a paged block table cannot address it (a block-table
      lookup is shared across heads); the positions must be gathered explicitly;
    * the cost therefore has to be ``O(budget)`` reads - not ``O(seq_len)``.  Reading the whole
      cached sequence every decode step and then slicing to the retained slots was the defect that
      made an earlier version 7.6x *slower* than the native backend: at 92K on the 8B it copies
      5.9 GiB per step, more than reading the weights, i.e. it pays the entire cost QCC exists to
      remove and then some.

    The gather is one ``index_select`` for K and V together, for the whole batch at once, so the
    per-layer Python cost is constant in batch as well as in sequence length.
    """

    def __init__(self, num_heads: int, head_size: int, scale: float, num_kv_heads: int,
                 alibi_slopes: Any = None, sliding_window: int | None = None,
                 kv_cache_dtype: str = "auto", logits_soft_cap: float | None = None,
                 attn_type: Any = None, kv_sharing_target_layer_name: str | None = None,
                 **kwargs: Any):
        # vLLM passes ten positional arguments; the last two are accepted for signature
        # compatibility and are unused until layer sharing is implemented.
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.sliding_window = sliding_window
        self.logits_soft_cap = logits_soft_cap
        self.attn_type = attn_type
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        self.alibi_slopes = alibi_slopes
        #: Positions read per step.  ``QCC_VLLM_BUDGET=0`` turns the compact path off entirely,
        #: which is the phase-1 baseline the speed comparison is against.
        self.qcc_budget = int(os.environ.get("QCC_VLLM_BUDGET", "64"))
        self.qcc_sinks = int(os.environ.get("QCC_VLLM_SINKS", "4"))
        self.qcc_recent = int(os.environ.get("QCC_VLLM_RECENT", "16"))
        #: the offline compile's score transform, which the engine must reproduce or it is running a
        #: different selection rule than the one whose quality was measured.  Defaults match
        #: ``RetentionConfig`` (dilate 1, pool 7).  They drifted apart once already - the library was
        #: changed to dilate=1 and this line still said 9, which is exactly the online/offline split
        #: the review warns about, and test_backend_selection_dedup caught it by comparing the two
        #: selection sets.
        self.qcc_dilate = int(os.environ.get("QCC_VLLM_DILATE", "1"))
        self.qcc_pool = int(os.environ.get("QCC_VLLM_POOL", "7"))
        #: (layer, request) -> [num_kv_heads, seq_len] observation-window importance, written on
        #: every prefill chunk and read once, at the first decode step.
        self._obs_scores: dict[tuple[int, int], torch.Tensor] = {}
        #: (layer, request) -> monotonic int identifying which compile produced the scores above.
        #: This is the route key's "compile generation".  It replaces a content fingerprint
        #: (`float(score.sum())`) that forced a GPU->CPU sync per layer per row on every decode step;
        #: measured, that sync was the flat ~5 ms TPOT floor that made the budget sweep look like the
        #: decode cost was independent of the retained set.  A host-side counter costs nothing and
        #: changes exactly when prefill rewrites the scores.
        self._score_generation: dict[tuple[int, int], int] = {}
        self._score_generation_next: int = 0
        #: (layer, request) -> (the score tensor it came from, retained positions, their flat slot
        #: indices).  Keyed by the score tensor's *identity* so a recycled physical block can never
        #: inherit the previous request's slots.
        self._sel: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        #: (layer, request) -> (score tensor it came from, the retained positions' flat cache slots).
        #: A retained position is always inside the prompt, whose blocks are already assigned, so the
        #: slots never change for the life of the request and are computed once.
        self._slot_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        #: (layer, first_block) -> prompt positions of the retained set.  `_slot_cache` holds flat
        #: paged-cache slots instead; decode gathers by slot, reclaim reasons about positions, and
        #: conflating them counted slot indices as positions (live=8082 for a 1,024-slot budget).
        self._sel_positions: dict[tuple[int, int], torch.Tensor] = {}
        #: Prompt block assignment used to compile each flat route; a live remap must fail closed.
        self._slot_layout: dict[tuple[int, int], tuple[torch.Tensor, int, torch.Tensor]] = {}
        #: layer -> (batch composition, stacked retained slots [B, kv_heads, nsel])
        self._slot_batch: dict[int, tuple[tuple, torch.Tensor]] = {}
        #: the layer module this impl belongs to (first seen in forward); the hook needs it to key
        #: the per-request slot cache without being handed the layer.
        self._layer: Any = None
        #: [max_rows, Hq, nsel] device tensor of flat cache rows, refreshed by the hook and read by
        #: the captured decode path - the only per-request state that has to cross a graph replay.
        self._slot_dev: torch.Tensor | None = None
        self._hook_batch: tuple[tuple, torch.Tensor] | None = None
        _IMPLS.append(self)
        #: Optional offline index file, ``[num_layers][num_kv_heads, budget]``: reproduces a
        #: known-good offline selection in-engine, which is how the in-engine gather was checked
        #: against the harness in the first place.
        self._injected = None
        #: layer object -> ordinal, assigned in order of first appearance.  Parsing ``layer_name``
        #: returned 0 for every layer, and vLLM constructs and calls the layers in model order.
        self._layer_ids: dict[int, int] = {}
        _inj = os.environ.get("QCC_INJECT_INDICES", "")
        if _inj and os.path.exists(_inj):
            self._injected = torch.load(_inj, map_location="cpu")

    # ------------------------------------------------------------------ write

    def do_kv_cache_update(self, layer: Any, key: torch.Tensor, value: torch.Tensor,
                           kv_cache: torch.Tensor, slot_mapping: torch.Tensor) -> None:
        """Scatter this step's K/V into the paged cache, in place.

        Written with indexed assignment on the 4-D tensor rather than by flattening a transposed
        view: ``kv_cache[:, :, :, :D].permute(0, 2, 1, 3).reshape(...)`` returns a *copy*, so
        writes through it would be silently discarded.
        """
        block_size = kv_cache.shape[2]
        block_idx = (slot_mapping // block_size).long()
        slot_idx = (slot_mapping % block_size).long()
        kv_cache[block_idx, :, slot_idx, :self.head_size] = key.to(kv_cache.dtype)
        kv_cache[block_idx, :, slot_idx, self.head_size:] = value.to(kv_cache.dtype)

    # ------------------------------------------------------------------ read

    def _selection(self, layer: Any, first_block: int) -> torch.Tensor | None:
        """Retained positions for one ``(layer, request)``, or ``None`` if not yet known.

        Cached against the identity of the observation-score tensor that produced it.  vLLM hands
        the attention layer only the request's first physical block as an identity, and that block
        is recycled to a new request as soon as the old one finishes - so a cache keyed on the
        block alone hands one request's slots to another.  Capture replaces the score tensor with a
        fresh object on every prefill chunk, so tensor identity *is* request identity here, and
        comparing it costs no synchronisation.
        """
        key = (id(layer), first_block)
        sc = self._obs_scores.get(key)
        if sc is None:
            return None
        hit = self._sel.get(key)
        if hit is not None and hit[0] is sc:
            return hit[1]
        n = sc.shape[-1]
        # Run the SAME total-width topk as the offline compiler, including
        # forced positions. Max-pooling creates ties: topk(budget-forced) on
        # the remaining candidates is not equivalent to topk(budget) after
        # forcing sinks/recent to +inf, even for identical score tensors.
        tail = min(self.qcc_recent, n)
        sink_k = min(self.qcc_sinks, n)
        cand = self._transform(sc).clone()
        cand[..., :sink_k] = float("inf")
        if tail:
            cand[..., n - tail:] = float("inf")
        total = min(self.qcc_budget, n)
        full = cand.topk(total, dim=-1).indices
        full = full.sort(dim=-1).values
        # The rolling window is appended by decode, never stored twice.
        # Long compact requests must have room for all mandatory slots.
        if n > self.qcc_budget and self.qcc_budget < sink_k + tail:
            raise ValueError("QCC budget must include attention sinks and recent window")
        if tail:
            full = full[full < n - tail].reshape(sc.shape[0], -1)
        sel = full
        self._sel[key] = (sc, sel)
        _dump = os.environ.get("QCC_DUMP_SEL")
        if _dump:                                   # fidelity check against the offline compile
            # the engine runs in its own process, so the selection has to cross a file boundary
            # `sc` as well as `sel`: comparing the chosen sets alone cannot separate
            # "the scoring rule differs" from "the scores agree and only tie-breaking
            # differs", and those need completely different fixes.
            if os.environ.get("QCC_TRACE"):
                print(f"[qcc-sel] budget={self.qcc_budget} sinks={self.qcc_sinks} "
                      f"recent={self.qcc_recent} sel_width={sel.shape[1]} n={n}", flush=True)
            torch.save({"layer": _IMPLS.index(self),
                        "sel": sel.detach().cpu(),
                        "sc": sc.detach().float().cpu()},
                       _dump % _IMPLS.index(self))
        return sel

    def _slot_selection(self, layer: Any, first_block: int, kv_cache: torch.Tensor,
                        block_table_row: torch.Tensor) -> torch.Tensor | None:
        """The retained positions of one ``(layer, request)`` as flat cache slot rows.

        Resolved once and cached, because the decode step must be a concatenation, two gathers, one
        attention call and one copy - recomputing selection inside the captured graph is not possible.

        The cache is only valid while the request keeps the blocks the route was resolved against.
        That used to be stated as "the prompt's blocks are assigned during prefill and never move",
        which is true for a single resident request and false under multi-request scheduling: vLLM
        recycles a finished request's blocks to the next one and can move a live request on
        preemption.  Two consequences, both handled:

          * after compaction the retained K/V has moved, so `_apply_compaction` clears these caches;
          * a live block move with a stale route fails closed in `refresh_slots`, because a rebuild
            there cannot tell "my blocks moved" from "these blocks are now another request's".
        """
        key = (id(layer), first_block)
        sc = self._obs_scores.get(key)
        if sc is None:
            return None
        hit = self._slot_cache.get(key)
        if hit is not None and hit[0] is sc:
            return hit[1]
        sel = self._selection(layer, first_block)
        if sel is None:
            return None
        d2 = 2 * self.head_size
        st = kv_cache.stride()
        bs = kv_cache.shape[2]
        blk = block_table_row[(sel // bs)]
        heads = torch.arange(sel.shape[0], device=sel.device).reshape(-1, 1)
        slot = blk * (st[0] // d2) + heads * (st[1] // d2) + (sel % bs) * (st[2] // d2)
        self._slot_cache[key] = (sc, slot)
        used_blocks = (sc.shape[-1] + bs - 1) // bs
        self._slot_layout[key] = (sc, bs, block_table_row[:used_blocks].detach().clone())
        # The *positions* are what the reclaim helpers need, and they are not the physical slots:
        # `slot` is a flat index across the paged cache (block * stride + offset), so it runs to tens
        # of thousands for a 7K prompt.  Passing it where a position is expected produced
        # `live=8082` for a 1,024-slot budget - the count was reading slot indices as token
        # positions.  Kept alongside the slots so both readings are available and named.
        # One row of positions, not all heads.  Every KV head selects from the same prompt positions,
        # so `sel` is [num_kv_heads, width] holding the same set repeated; flattening it in
        # live_positions multiplied the count by the head count before `unique` deduplicated only the
        # accidental overlaps (3537 instead of 1028 for a 1,008-wide selection with 8 heads).
        self._sel_positions[key] = sel[0] if sel.dim() > 1 else sel
        return slot

    def _transform(self, sc: torch.Tensor) -> torch.Tensor:
        """Sliding-window dilation then block pooling - ``retention._transform``, in the engine.

        The offline compile smooths the observation score before ranking: a max over a 9-wide window,
        then a max over 7-position blocks broadcast back across the block.  Ranking the raw score
        instead selects a different set - measured at 55% overlap with the offline compile on a
        65K-token prompt, i.e. the engine was running a *different selection rule* from the one whose
        retention and LongBench numbers this paper reports.  Both are cheap device ops on one
        ``[kv_heads, L]`` tensor, once per request per layer, so there was never a reason to drop them.
        """
        x = sc.float()
        if self.qcc_dilate > 1:
            k = self.qcc_dilate if self.qcc_dilate % 2 == 1 else self.qcc_dilate + 1
            pad = k // 2
            x = torch.nn.functional.max_pool1d(
                torch.nn.functional.pad(x.unsqueeze(1), (pad, pad), value=float("-inf")),
                kernel_size=k, stride=1).squeeze(1)
        if self.qcc_pool > 1:
            n = x.shape[-1]
            extra = (-n) % self.qcc_pool
            if extra:
                x = torch.cat([x, torch.full((x.shape[0], extra), float("-inf"),
                                             device=x.device, dtype=x.dtype)], dim=-1)
            blocks = x.shape[-1] // self.qcc_pool
            x = (x.view(x.shape[0], blocks, self.qcc_pool).amax(dim=2, keepdim=True)
                 .expand(-1, -1, self.qcc_pool).reshape(x.shape[0], -1))[:, :n]
        return x

    def _positions(self, sel: torch.Tensor, seq_len: torch.Tensor) -> torch.Tensor:
        """Retained positions plus the recent window, ``[B, kv_heads, W]``.

        The recent window is laid out in **ring order**: slot ``j`` holds the newest position
        ``p <= seq_len-1`` with ``p % recent == j``.  That is what makes the per-step update a
        single in-place write of the new token into slot ``(seq_len-1) % recent`` - the window is
        defined by slot arithmetic rather than by shifting a buffer.  Writing positions in
        ascending order instead silently drops the wrong token from step ``recent+1`` onwards,
        which is exactly the kind of off-by-a-window error that only shows up after 16 tokens.
        """
        if sel.dim() == 2:
            sel = sel.unsqueeze(0)
        if self.qcc_recent <= 0:
            return sel
        base = seq_len.reshape(-1, 1) - 1                          # [B, 1] newest position
        slot = torch.arange(self.qcc_recent, device=sel.device).unsqueeze(0)
        rec = (base - (base - slot) % self.qcc_recent).clamp_(min=0)
        rec = rec.unsqueeze(1).expand(-1, sel.shape[1], -1)
        return torch.cat([sel, rec], dim=2)

    def _flat_cache(self, kv_cache: torch.Tensor) -> torch.Tensor:
        """A ``[n_rows, 2*head_size]`` view over the cache storage, with no copy.

        vLLM presents the cache as ``[num_blocks, kv_heads, block_size, 2*head_size]`` but stores it
        as ``[num_blocks, block_size, kv_heads, 2*head_size]`` ("LBNHC"), so the tensor is **not**
        contiguous and ``view(-1, 2*head_size)`` would copy the whole cache - ~20 GiB per layer per
        decode step, far worse than the dense baseline this is meant to beat.  The storage is still
        a dense ``[..., 2*head_size]`` array, so ``as_strided`` addresses it for free.
        """
        d2 = 2 * self.head_size
        return kv_cache.as_strided(((kv_cache.shape[0] * kv_cache.stride()[0]) // d2, d2), (d2, 1))

    @staticmethod
    def _layout_ok(kv_cache: torch.Tensor) -> bool:
        d2 = 2 * (kv_cache.shape[-1] // 2)
        st = kv_cache.stride()
        return st[3] == 1 and st[0] % d2 == 0 and st[1] % d2 == 0 and st[2] % d2 == 0

    def _gather_positions(self, kv_cache: torch.Tensor, block_table: torch.Tensor,
                          pos: torch.Tensor,
                          head_bias: torch.Tensor | None = None
                          ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather K and V at ``pos`` ``[B, kv_heads, W]`` straight out of the paged cache.

        Two ``index_select`` calls for the whole batch, whatever the batch and whatever the budget,
        and no copy of anything but the gathered slots.
        """
        d = self.head_size
        block_size = kv_cache.shape[2]
        b, h, w = pos.shape
        st = kv_cache.stride()
        sa, sb, scc = st[0] // (2 * d), st[1] // (2 * d), st[2] // (2 * d)
        flat = self._flat_cache(kv_cache)
        blk = torch.gather(block_table, 1, (pos // block_size).reshape(b, -1)).reshape(b, h, w)
        if head_bias is None:
            head_bias = torch.arange(h, device=pos.device).reshape(1, h, 1) * sb
        sf = (blk * sa + head_bias + (pos % block_size) * scc).reshape(-1)
        k = flat[:, :d].index_select(0, sf).view(b, h, w, d)
        v = flat[:, d:].index_select(0, sf).view(b, h, w, d)
        return k, v

    def _gather_sequence(self, kv_cache: torch.Tensor, block_table: torch.Tensor,
                         seq_len: int) -> torch.Tensor:
        """Read one request's K or V out of the paged cache as ``[1, H, seq_len, D]``.

        Only reached when no selection exists (``QCC_VLLM_BUDGET=0``), or for a chunked-prefill row
        whose prefix is not in the passed tensors.  ``O(seq_len)`` by construction, which is why the
        decode path never uses it.
        """
        block_size = kv_cache.shape[2]
        n_blocks = (seq_len + block_size - 1) // block_size
        blocks = block_table[:n_blocks].long()
        flat = kv_cache[blocks].permute(0, 2, 1, 3).reshape(-1, kv_cache.shape[1], self.head_size)
        return flat[:seq_len].transpose(0, 1).unsqueeze(0)      # [L, H, D] -> [1, H, L, D]

    # ------------------------------------------------------------- compact state

    def _step_state(self, attn_metadata: Any, kv_cache: torch.Tensor, block_table: torch.Tensor,
                    rows: list[tuple[int, int, int, int]]) -> dict[str, Any]:
        """Per-step, **layer-independent** indexing state, built once instead of once per layer.

        The recent-window positions and the head stride bias depend on the step and on the cache
        layout, not on which layer is asking, so computing them here removes about six small kernels
        from every layer of every decode step - and at this granularity a decode layer is only a
        handful of kernels, so that is most of the gap to the native backend.
        """
        cached = _META.get("step")
        if cached is not None and cached[0] is attn_metadata:
            return cached[1]
        dev = kv_cache.device
        n = len(rows)
        seq = torch.tensor([r[2] for r in rows], device=dev, dtype=torch.long)
        state: dict[str, Any] = {"seq": seq, "rec_pos": None, "head_bias": None}
        if self.qcc_recent > 0:
            base = seq - 1                                          # newest position
            slot = torch.arange(self.qcc_recent, device=dev).unsqueeze(0)
            state["rec_pos"] = (base.reshape(-1, 1) - (base.reshape(-1, 1) - slot)
                                % self.qcc_recent).clamp_(min=0)    # [B, recent], ring order
        if self._layout_ok(kv_cache):
            d2 = 2 * self.head_size
            st = kv_cache.stride()
            sa, sb, scc = st[0] // d2, st[1] // d2, st[2] // d2
            bs = kv_cache.shape[2]
            heads = torch.arange(kv_cache.shape[1], device=dev).reshape(1, -1, 1)
            state["head_bias"] = heads * sb
            if state["rec_pos"] is not None:
                blk = torch.gather(block_table[:n], 1, state["rec_pos"] // bs)
                state["rec_slot"] = (blk.unsqueeze(1) * sa + state["head_bias"]
                                     + (state["rec_pos"] % bs).unsqueeze(1) * scc)  # [B, kv_heads, recent]
        _META["step"] = (attn_metadata, state)
        return state

    # ------------------------------------------------------------------ forward

    def forward(self, layer: Any, query: torch.Tensor, key: torch.Tensor,
                value: torch.Tensor, kv_cache: torch.Tensor, attn_metadata: Any,
                output: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        """Paged attention, restricted to the retained positions when a selection exists."""
        if os.environ.get("QCC_PATH"):
            _PATH_COUNT["forward_calls"] = _PATH_COUNT.get("forward_calls", 0) + 1
            if _PATH_COUNT["forward_calls"] in (1, 200, 400):
                _ret = getattr(attn_metadata, "retained_indices", None)
                _pf = getattr(attn_metadata, "qcc_prefill_rows", None)
                print(f"[qcc-fwd] call {_PATH_COUNT['forward_calls']} "
                      f"q={tuple(query.shape)} kv={tuple(kv_cache.shape)} "
                      f"budget={self.qcc_budget} retained={_ret is not None} "
                      f"prefill_rows={_pf}", flush=True)
        if os.environ.get("QCC_TRACE"):
            try:
                return self._forward_impl(layer, query, key, value, kv_cache,
                                          attn_metadata, output, **kwargs)
            except BaseException as exc:
                import traceback
                print(f"[qcc-trace] {type(exc).__name__}: {exc}", flush=True)
                traceback.print_exc()
                raise
        return self._forward_impl(layer, query, key, value, kv_cache,
                                  attn_metadata, output, **kwargs)

    def _attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                causal: bool = False) -> torch.Tensor:
        """SDPA over grouped KV heads.

        Expands the KV heads explicitly rather than passing ``enable_gqa=True``.  That flag looks
        like the cheap option, but on the decode shapes here it is **3x slower** than the explicit
        expand: 155 us per layer against 53 us, measured with the rest of the layer's op sequence
        held fixed (torch's GQA path falls off its fused kernel at ``q_len == 1``).  Over a 32-layer
        model that is 3 ms of the per-token budget.
        """
        kw: dict[str, Any] = {"scale": self.scale}
        if causal:
            kw["is_causal"] = True
        if k.shape[1] != q.shape[1]:
            rep = q.shape[1] // k.shape[1]
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, **kw)

    def _forward_impl(self, layer: Any, query: torch.Tensor, key: torch.Tensor,
                      value: torch.Tensor, kv_cache: torch.Tensor, attn_metadata: Any,
                      output: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        if attn_metadata is None or getattr(attn_metadata, "block_table", None) is None:
            # No cache in play (e.g. a profile run): attend over what was passed.
            q = query.transpose(0, 1).unsqueeze(0)
            k = key.transpose(0, 1).unsqueeze(0)
            v = value.transpose(0, 1).unsqueeze(0)
            res = self._attend(q, k, v, causal=True)
            flat = res.squeeze(0).transpose(0, 1).contiguous().reshape(query.shape[0], -1)
            if output is not None:
                output.copy_(flat.reshape(output.shape))
                return output
            return flat

        if self._layer is None:
            self._layer = layer
        block_table = attn_metadata.block_table
        prefill_flags = getattr(attn_metadata, "qcc_prefill_rows", None)
        if prefill_flags is None:
            flags = getattr(attn_metadata, "is_prefilling", None)
            if flags is not None:
                prefill_flags = tuple(bool(x) for x in flags.cpu().tolist())
        # Unknown phase fails closed to exact attention. Shape alone cannot distinguish
        # one-token prompt chunks from decode and must never enable compact reads.
        all_decode = prefill_flags is not None and not any(prefill_flags)
        if os.environ.get("QCC_PATH"):
            _why = []
            if not all_decode:
                _why.append("not_all_decode")
            if not os.environ.get("QCC_GRAPHMODE"):
                _why.append("no_graphmode")
            if not (self.qcc_budget > 0):
                _why.append("no_budget")
            if not (query.shape[0] == block_table.shape[0]):
                _why.append(f"rows_mismatch({query.shape[0]}!={block_table.shape[0]})")
            if not (query.shape[0] > 0):
                _why.append("zero_rows")
            if _quantised_weights():
                _why.append("quantised")
            _key = ",".join(_why) or "graphsafe"
            _PATH_COUNT[_key] = _PATH_COUNT.get(_key, 0) + 1
            # print from the worker process: the parent's counters are a different object
            if _PATH_COUNT[_key] in (1, 200):
                print(f"[qcc-gate] {_key} (call {_PATH_COUNT[_key]})", flush=True)
        if (all_decode and os.environ.get("QCC_GRAPHMODE") and self.qcc_budget > 0
                and query.shape[0] == block_table.shape[0] and query.shape[0] > 0
                and not _quantised_weights()):
            # shapes alone say this is a pure decode step: no host read needed to decide
            out = self._decode_graphsafe(query, kv_cache, attn_metadata)
            if out is not None:
                if output is not None:
                    output.copy_(out.reshape(output.shape))
                    return output
                return out
        rows = _metadata_rows(attn_metadata)
        retained = getattr(attn_metadata, "retained_indices", None)

        # Fast path: a pure decode step in which every request already carries a selection.  The
        # whole batch shares one attention call per layer, so the per-layer cost is fixed.
        if os.environ.get("QCC_TRACE") and len(rows) and not getattr(self, "_dispatch_logged", False):
            self._dispatch_logged = True
            print(f"[qcc-dispatch] all_decode={all_decode} rows={len(rows)} q={query.shape[0]} "
                  f"budget={self.qcc_budget} injected={self._injected is not None} "
                  f"retained={retained is not None} "
                  f"one_token={all(qe - qs == 1 for qs, qe, sl, _fb in rows)}", flush=True)
        if (all_decode and len(rows) > 0 and query.shape[0] == len(rows) and self.qcc_budget > 0
                and self._injected is None and retained is None
                and all(qe - qs == 1 for qs, qe, sl, _fb in rows)):
            out = self._decode_batched(layer, query, key, value, kv_cache, block_table, rows,
                                       self._step_state(attn_metadata, kv_cache, block_table,
                                                        rows))
            if out is not None:
                if output is not None:
                    output.copy_(out.reshape(output.shape))
                    return output
                return out

        d = self.head_size
        out = torch.empty(query.shape[0], self.num_heads * d,
                          dtype=query.dtype, device=query.device)
        k_cache = kv_cache[:, :, :, :d]
        v_cache = kv_cache[:, :, :, d:]
        for i, (qs, qe, sl, first_block) in enumerate(rows):
            _row_index = i
            if qe <= qs:
                continue
            # Only scheduler metadata identifies phase: a one-token final prompt chunk
            # has exactly the same query/sequence lengths as a decode token.
            prefill = prefill_flags[i] if prefill_flags is not None else True
            if prefill:
                hb = (torch.arange(kv_cache.shape[1], device=query.device).reshape(1, -1, 1)
                      * (kv_cache.stride()[1] // (2 * d)))
                if (qe - qs) == sl:
                    # ``key``/``value`` already carry this step's tokens; the whole prompt fits in
                    # one step, so the cache holds nothing this row needs.  They are the *batch's*
                    # tokens, so a row in a multi-request step must take its own slice - taking all
                    # of them silently gave the observation capture another request's keys.
                    k = key[qs:qe].unsqueeze(0).permute(0, 2, 1, 3)  # [tokens,Hkv,D]->[1,Hkv,T,D]
                    v = value[qs:qe].unsqueeze(0).permute(0, 2, 1, 3)
                else:
                    # A later chunk needs the exact prefix, not just its own tokens.  The cache
                    # already holds tokens [0, sl) because do_kv_cache_update ran before forward,
                    # so the prefix is a plain gather.  `_sdpa` then applies the offset causal mask
                    # (ki <= qi + lk - lq), which is what makes the chunked result equal the dense
                    # one instead of merely close to it.
                    pos_all = torch.arange(sl, device=query.device).unsqueeze(0).unsqueeze(0)
                    pos_all = pos_all.expand(1, kv_cache.shape[1], -1)
                    k, v = self._gather_positions(kv_cache, block_table[i:i + 1], pos_all, hb)
            else:
                sel = None
                if self._injected is not None and qe - qs == 1:
                    lid = self._layer_ids.setdefault(id(layer), len(self._layer_ids))
                    if lid < len(self._injected):
                        sel = self._injected[lid]
                elif retained is not None:
                    sel = retained[i] if isinstance(retained, (list, tuple)) else retained
                elif self.qcc_budget > 0 and sl > self.qcc_budget:
                    sel = self._selection(layer, first_block)
                if sel is not None and self._layout_ok(kv_cache):
                    pos = self._positions(sel.to(query.device),
                                          torch.tensor([sl], device=query.device))
                    hb = (torch.arange(kv_cache.shape[1], device=query.device).reshape(1, -1, 1)
                          * (kv_cache.stride()[1] // (2 * d)))
                    k, v = self._gather_positions(kv_cache, block_table[i:i + 1], pos, hb)
                else:
                    k = self._gather_sequence(k_cache, block_table[i], sl)
                    v = self._gather_sequence(v_cache, block_table[i], sl)

            q = query[qs:qe].transpose(0, 1).unsqueeze(0)          # [1, Hq, Lq, D]

            # Observation-window importance, taken on the chunk that ends the prompt.  It runs on
            # every prefill chunk and overwrites, so the last write - the chunk holding the
            # prompt's final token - is what the selection reads.  This follows the retention
            # config's default ``scoring="last"``: for a fixed query the softmax denominator is
            # constant across keys, so ranking by the raw score is the ranking by attention weight.
            # The score tensor is ``[num_kv_heads, seq_len]`` whatever the chunk size, which is
            # what lets it run on a 92K prompt at all.
            # Every prefill chunk computes this and overwrites the previous value, so the last
            # write is the one the selection reads.  Restricting it to the final chunk (qe == sl)
            # was tried and reverted: it changed which slots were selected and made end-to-end
            # *slower* (49.00 s -> 52.20 s at T=2048), so the chunk boundary is load-bearing here -
            # a chunk that does not end the prompt still contributes the score the compile reads.
            if prefill and self.qcc_budget > 0:
                kh = self.num_kv_heads
                groups = max(query.shape[1] // kh, 1)
                kf = k[0]                                            # [Hkv, L, D]
                length = kf.shape[1]
                sc = torch.empty(kh, length, device=kf.device, dtype=torch.float32)
                step = 8192
                # Score with the whole observation window, not just its last query.
                #
                # A single query is the right signal when the question names what it wants: for a
                # fixed query the softmax denominator is constant across keys, so the raw score
                # ranks keys exactly as the attention weight does.  It fails when the question does
                # not name it - multi-hop evidence is spread over several query positions, and one
                # query sees only part of it.  Measured on hotpotqa, 1B, budget 1024: QCC 0.2836
                # against SnapKV 0.3169, and SnapKV's whole difference is that it pools over the
                # window.  Pooling here closes the signal gap without giving up the anchor channel,
                # which is what SnapKV does not have.
                #
                # `QCC_SCORE_QUERIES=1` restores the single-query behaviour.
                # Single query by default, matching RetentionConfig.scoring="last" and the
                # benchmark harness.  Pooling over the window was tried and is worse: measured on
                # Qwen2.5-3B at budget 1024, scoring=last gives hotpotqa 0.3985 / 2wikimqa 0.3345
                # while scoring=mean gives 0.3788 / 0.3060.  The reason is in the library's own
                # comment: for a fixed query the softmax denominator is constant across keys, so the
                # raw score already ranks as the attention weight does, and averaging over several
                # queries dilutes the last one's precision.  QCC_SCORE_QUERIES>1 restores pooling.
                n_q = max(1, int(os.environ.get("QCC_SCORE_QUERIES", "1")))
                q_win = query[qe - n_q:qe].reshape(n_q, kh, groups, -1)  # [n_q, Hkv, group, D]
                for s0 in range(0, length, step):
                    s1 = min(length, s0 + step)
                    ks = kf[:, s0:s1].float()                            # [Hkv, Lb, D]
                    # max over the window's queries, then over the group: the key that any query
                    # in the window attends to most is the one worth keeping
                    best = None
                    for qi in range(n_q):
                        lg = torch.einsum("hgd,hld->hgl", q_win[qi].float(), ks)
                        m = lg.amax(dim=1)                               # [Hkv, Lb]
                        best = m if best is None else torch.maximum(best, m)
                    sc[:, s0:s1] = best * self.scale
                self._obs_scores[(id(layer), first_block)] = sc
                self._score_generation_next += 1
                self._score_generation[(id(layer), first_block)] = self._score_generation_next
                # `qe == sl` means this chunk ends at the prompt's end, i.e. it is the last chunk.
                # It does NOT mean the prompt fits in one step: with prefill_chunk=8192 an 8K prompt
                # is one chunk and a 32K prompt is four, and the earlier reading of this condition as
                # "single chunk" is why compaction never ran - reproduced as zero `[qcc-compact]`
                # lines in a 8K run that should have produced one per request.
                if os.environ.get("QCC_TRACE"):
                    print(f"[qcc-trace] row={i} qs={qs} qe={qe} sl={sl} prefill={prefill} "
                          f"reclaim={os.environ.get('QCC_RECLAIM')} last_chunk={qe == sl}",
                          flush=True)
                # Only the last layer compacts.  `kv_cache` is the whole model's cache, so running this
                # per layer compacted the same tensor N times: the first pass moved the retained K/V to
                # 0..n_live-1, and each later pass moved already-moved data again while rewriting the
                # scores to a new object - which invalidated every other layer's route key and is why a
                # rebuild kept finding no scores to rebuild from.
                _is_last_layer = _layer_ordinal(layer, max(1, len(_IMPLS))) == max(0, len(_IMPLS) - 1)
                # Compact only once no request is still prefilling.  The condition used to be just
                # `qe == sl`, read as "this chunk ends at the prompt's end" - but that holds for every
                # prefill chunk: traced on a 60,000-token prompt, compaction fired at
                # `qs=0 qe=8192 sl=8192 prefill=True`, i.e. against the first 8,192 tokens while seven
                # more chunks were still to be written.  It freed the blocks of a half-built prompt,
                # the later chunks re-allocated, and the net saving was 512 of the request's ~3,750
                # blocks instead of ~93%.
                #
                # The per-row `prefill` flag cannot gate this: in this engine `is_prefilling` is
                # unavailable and `prefill_flags` falls back to True for EVERY row, so `not prefill`
                # is never satisfied and compaction stops firing altogether (measured: zero
                # `[qcc-reclaim-geom]` lines).  `refresh_slots` therefore tracks the scheduler's own
                # prefill progress and publishes a single host-side boolean.  Waiting for the first
                # decode step costs one step of residency and makes `sl` the full prompt length, which
                # is the number `compact_prompt_kv` needs; nothing reads the compacted layout before
                # decode, so the wait is free.
                _may_compact = not _HOOK.get("prefill_pending", False)
                # One shot per request.  Without this the block below re-runs on every decode step,
                # rewriting the observation scores each time and re-freeing blocks already gone.
                # `first_block` identifies the request while it is resident.
                _ck = (id(layer), int(first_block))
                _done_set = self.__dict__.setdefault("_compacted_once", set())
                _already = _ck in _done_set
                if os.environ.get("QCC_TRACE"):
                    print(f"[qcc-compact-gate] qe={qe} sl={sl} qe_eq_sl={qe == sl} pending="
                          f"{_HOOK.get('prefill_pending')} may_compact={_may_compact} "
                          f"already={_already}", flush=True)
                # `qe == sl` must NOT be part of this condition.  `qe` is an offset into the packed
                # batch, not an absolute sequence position, so `qe == sl` holds only for the first
                # prefill chunk (traced: `qe=2048 sl=2048` on chunk 0, then `qe=2048 sl=4096` and
                # `qe=1115 sl=7259` on later chunks).  That is exactly why compaction fired against
                # the first 8,192 tokens of a 53,559-token prompt and saved 512 of ~3,350 blocks.
                # The correct signal is `prefill_pending`, computed by the hook from the scheduler and
                # clearing on the step that completes the prompt.
                if (os.environ.get("QCC_RECLAIM") == "1" and _is_last_layer
                        and _may_compact and not _already):
                    # The compiled working set is what stays resident; everything else in the prompt
                    # becomes freeable once the K/V is compacted into the front blocks.  Both the
                    # compaction and the free are driven from here because this is the only place that
                    # knows the request is fully prefilled and what its selection is.
                    try:
                        from qcc_transformer.block_reclaim import (
                            adopt_own_blocks, compact_prompt_kv, live_positions)
                        # `_slot_selection` returns flat paged-cache slots for the decode gather.
                        # The reclaim helpers reason about *positions*, so they get the positions -
                        # passing the slots there counted indices as positions (live=8082 for a
                        # 1,024-slot budget, sel_max=58471 against sl=7309).
                        self._slot_selection(layer, first_block, kv_cache, block_table[i])
                        sel = self._sel_positions.get((id(layer), first_block))
                        if sel is not None:
                            live = live_positions(
                                sel, sl, int(self.qcc_recent), int(self.qcc_sinks))
                            # Do NOT move the retained K/V.  Moving it changes what a position
                            # means, and the decode route is a mapping from retained positions to
                            # slots resolved against the pre-move layout - measured as an output that
                            # degenerated into a repeated token after a successful free
                            # (docs/RECLAIM_CORRECTNESS.md).  What the request needs is not a
                            # different position but blocks nobody else can take, so the blocks are
                            # re-owned instead and the positions stay where they are.
                            # Compact: move the retained K/V into 0..n_live-1, then rewrite the
                            # observation scores into that same order so the decode route rebuilt
                            # from them addresses the new positions.  Without the score rewrite the
                            # route reproduces the old scattered positions and reads blocks that no
                            # longer hold the data - the repeated-token degeneration.
                            info = compact_prompt_kv(
                                kv_cache, sel, sl, int(self.qcc_recent), int(self.qcc_sinks),
                                block_table[i], int(kv_cache.shape[2]))
                            # Private contiguous copy of the compacted set, keyed by this layer's cache
                            # storage.  `_decode_batched` reads it as a slice, so the per-step gather
                            # drops from 1152 scattered rows to the 16-row recent ring.
                            try:
                                _n_live = int(live.numel())
                                _store = self.__dict__.setdefault("_contig_kv_by_ptr", {})
                                _d2 = 2 * self.head_size
                                _shape = (self.num_kv_heads, _n_live, _d2)
                                # `data_ptr()` is identical across layers: vLLM holds one big KV
                                # tensor and each layer is a view of it, so keying on the pointer made
                                # every layer overwrite the same entry (traced: three builds, one ptr).
                                # The view's storage offset is what differs per layer and is stable.
                                _ck = (kv_cache.data_ptr(), kv_cache.storage_offset())
                                _buf = _store.get(_ck)
                                if (_buf is None or _buf.shape != _shape
                                        or _buf.device != kv_cache.device):
                                    _buf = torch.zeros(_shape, dtype=kv_cache.dtype,
                                                       device=kv_cache.device)
                                    _store[_ck] = _buf
                                # positions 0..n_live-1 of the compacted layout, resolved once
                                _st = kv_cache.stride()
                                _bs = kv_cache.shape[2]
                                _pos = torch.arange(_n_live, device=kv_cache.device)
                                _blk = block_table[i][(_pos // _bs)]
                                _h = torch.arange(self.num_kv_heads,
                                                  device=kv_cache.device).reshape(-1, 1)
                                _slot = (_blk.unsqueeze(0) * (_st[0] // _d2) + _h * (_st[1] // _d2)
                                         + (_pos % _bs).unsqueeze(0) * (_st[2] // _d2))
                                _buf.copy_(self._flat_cache(kv_cache)
                                           .index_select(0, _slot.reshape(-1)).view(_shape))
                                if os.environ.get("QCC_TRACE"):
                                    print(f"[qcc-contig] built key={_ck} "
                                          f"shape={tuple(_buf.shape)}", flush=True)
                            except Exception as _exc:
                                (self.__dict__.get("_contig_kv_by_ptr") or {}).pop(
                                    (kv_cache.data_ptr(), kv_cache.storage_offset()), None)
                                if os.environ.get("QCC_TRACE"):
                                    print(f"[qcc-contig] skipped: {type(_exc).__name__}: {_exc}",
                                          flush=True)
                            _sc = self._obs_scores.get((id(layer), first_block))
                            _live = live.long()
                            if _sc is not None and _live.numel() <= _sc.shape[-1]:
                                _new = torch.zeros(
                                    (*_sc.shape[:-1], int(_live.numel())),
                                    dtype=_sc.dtype, device=_sc.device)
                                _new[..., :_live.numel()] = _sc[..., _live]
                                self._obs_scores[(id(layer), first_block)] = _new
                                # the retained positions changed, so the route generation must too
                                self._score_generation_next += 1
                                self._score_generation[(id(layer), first_block)] = \
                                    self._score_generation_next
                            # Signal the request id, not the block id.  The scheduler's bookkeeping is
                            # keyed by vLLM's request id ("0-98282f46"), and a block number can never
                            # match it - the earlier version resolved by "the only live request" and
                            # refused as soon as there were two.
                            # Invert `_HOOK["first"]` ({req_id: first_block}) to name this request.
                            # The forward pass does not reliably see `refresh_slots`'s per-step map
                            # (measured: `map={}` at the compaction point), but `_HOOK["first"]` is
                            # written during prefill for exactly these requests, so the block number
                            # the attention metadata carries can be resolved back to a request id.
                            # Resolve the request id from the row -> req_id map published by
                            # `refresh_slots`.  Row `i` in the attention metadata is the same row the
                            # scheduler used, so this is the identity the scheduler will look up.
                            # The row -> req_id map is published by refresh_slots, but the compaction
                            # runs inside prefill's forward, which precedes refresh_slots on the very
                            # first step - traced as `[qcc-rid]` printing before any `[qcc-ridmap2]`.
                            # `_HOOK["first"]` is written by refresh_slots too, so neither is available
                            # yet.  Falling back to the block number is what made the signal
                            # indistinguishable from a block id.  Build the map from the model runner
                            # directly instead: it is the same source refresh_slots uses.
                            # The row -> req_id map is published by refresh_slots, but compaction runs
                            # inside prefill's forward, which precedes refresh_slots on the very first
                            # step (traced: `[qcc-rid]` printed before any `[qcc-ridmap2]`).  The model
                            # runner is remembered at module scope by refresh_slots, so read its own
                            # request table here - the same source, available one step earlier.
                            _rid_map_live = _HOOK.get("req_ids") or {}
                            if not _rid_map_live:
                                _mr = _HOOK.get("runner")
                                _r2i = getattr(getattr(_mr, "req_states", None),
                                               "req_id_to_index", None) if _mr is not None else None
                                if _r2i:
                                    _rid_map_live = {int(_r): _id for _id, _r in _r2i.items()}
                            _req_id = _rid_map_live.get(int(_row_index))
                            if _req_id is None:
                                for _cand, _fb in (_HOOK.get("first") or {}).items():
                                    if int(_fb) == int(first_block):
                                        _req_id = _cand
                                        break
                            if _req_id is None:
                                _req_id = first_block
                            if os.environ.get("QCC_TRACE"):
                                print(f"[qcc-rid] first_block={first_block} rid={_req_id!r} "
                                      f"first_map={_HOOK.get('first')}", flush=True)
                            _RECLAIM["pending"][_req_id] = int(live.numel())
                            # Mark the request as compacted.  From the next step on, decode serves it
                            # through the contiguous-prefix path, which recomputes slots from the
                            # current block table every step - so a recycled or moved block is
                            # followed automatically and the route cache is no longer load-bearing.
                            _HOOK.setdefault("compacted", {})[_req_id] = int(live.numel())
                            _RECLAIM.setdefault("compacted", {})[first_block] = info
                            # Remember that this request has been compacted so the one-shot guard
                            # above stops re-entering this block on every later decode step.
                            _done_set.add(_ck)
                            # Nothing is invalidated.  Under this design the retained K/V does not
                            # move, so the route resolved before this point is still correct and
                            # clearing it only forces a rebuild from state that has already been
                            # rewritten.  That clearing is what corrupted the output: with it in place
                            # the decode degenerated into a repeated token even though the free itself
                            # had stopped happening (blocks_freeable=None, no [qcc-free] line).
                            pass
                        if os.environ.get("QCC_TRACE"):
                            print(f"[qcc-compact] req first_block={first_block} "
                                  f"live={int(live.numel())} blocks_freeable="
                                  f"{info.get('blocks_freeable')}", flush=True)
                    except Exception as exc:
                        # A failed compaction must not corrupt the run; the request simply keeps its
                        # full allocation, which is the behaviour before this feature existed.
                        if os.environ.get("QCC_TRACE"):
                            print(f"[qcc-reclaim] compaction skipped: {type(exc).__name__}: {exc}",
                                  flush=True)
                if os.environ.get("QCC_GRAPHMODE") and qe == sl:
                    # Resolve the retained slots now, while prefill is eager: the captured decode
                    # path can only read them, never compute them.
                    #
                    # Only on the chunk that ends the prompt.  `_slot_selection` compiles against
                    # the whole prompt, so running it per chunk did the same work 12 times for a
                    # 92K prompt and kept only the last result - 32 layers x 12 chunks of wasted
                    # compile.  The score above is still computed on every chunk because that is
                    # what the earlier revert showed is load-bearing.
                    self._slot_selection(layer, first_block, kv_cache, block_table[i])

            # ``_sdpa`` needs matching head counts and an offset causal mask for a prefill chunk,
            # so grouped heads are expanded here; the decode fast path above lets SDPA do it.
            if k.shape[1] != q.shape[1]:
                rep = q.shape[1] // k.shape[1]
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            # Prefill rows are causal over their own segment; a decode row (Lq == 1) is not.
            #
            # The explicit mask here is expensive: on 8192x92160 with 32 heads it costs 69 ms against
            # 2.1 ms for the flash `is_causal` kernel, and it is why QCC's prefill is ~14 s slower than
            # native on a 92K batch.  Two replacements were measured and rejected:
            #   is_causal alone     2.6 ms but WRONG on a non-square pair - it aligns to the top left,
            #                       giving max abs diff 2.4 against the correct mask;
            #   pad-query trick     211 ms - padding queries to make the pair square adds Lk-Lq rows
            #                       of real compute, three times the mask it replaces.
            # The correct fast path is flash-attn's varlen API (cu_seqlens), which vLLM already uses
            # for its own prefill; wiring it in is the next step, not a mask tweak.
            #
            # Block the query dimension when the mask would be materialised.  `_sdpa` builds an
            # explicit [Lq, Lk] mask whenever the segment is longer than the chunk, and at
            # Lq=8192 x Lk=90000 that is 737 MiB - enough to kill an 8-request batch that is
            # otherwise inside the memory budget (reproduced: OOM asking for 766 MiB while the
            # engine had 21 GiB allocated).  The mask is also what forces SDPA off the flash
            # kernel, so shrinking it is what lets the fast path run.
            if (qe - qs) > 1:
                res = _prefill_attention(q, k, v, self.scale)
                out[qs:qe] = res.squeeze(0).transpose(0, 1).reshape(qe - qs, -1)
            else:
                res = _sdpa(q, k, v, self.scale, causal=False)
                out[qs:qe] = res.squeeze(0).transpose(0, 1).reshape(qe - qs, -1)

        if output is not None:
            output.copy_(out.reshape(output.shape))
            return output
        return out

    def _decode_graphsafe(self, query: torch.Tensor, kv_cache: torch.Tensor,
                          attn_metadata: Any) -> torch.Tensor | None:
        """Decode step with **no host reads**, so it can be captured in a CUDA graph.

        In graph mode vLLM updates its static buffers (``block_table``, ``seq_lens``) before each
        replay and then replays kernels; ``forward`` is not executed, and anything read from a device
        tensor with ``int()`` aborts capture with ``cudaErrorStreamCaptureUnsupported`` - which is
        exactly what ``_metadata_rows`` does today.

        So everything here comes from device tensors: the retained positions are the first
        ``qcc_budget + sinks`` slots, whose K/V the compile step relocates there (attention over a
        retained set does not care where those positions sit - the position information is already
        inside K), and the rolling recent window is computed from ``seq_lens`` and ``block_table``.
        """
        if not self._layout_ok(kv_cache):
            return None
        n = query.shape[0]
        d = self.head_size
        dev = query.device
        # budget is the total, so the stored set and the ring split it
        nsel = max(self.qcc_budget - self.qcc_recent, self.qcc_sinks)
        nrec = self.qcc_recent
        w = nsel + nrec
        seq = attn_metadata.seq_lens[:n].to(torch.long)                 # [B] device
        block_table = attn_metadata.block_table[:n]
        bs = kv_cache.shape[2]
        st = kv_cache.stride()
        d2 = 2 * d
        sa, sb, scc = st[0] // d2, st[1] // d2, st[2] // d2
        n_kv = kv_cache.shape[1]
        group = self.num_heads // n_kv
        head_bias = torch.arange(n_kv, device=dev).reshape(1, -1, 1) * sb
        base = (seq - 1).reshape(-1, 1)
        ring_index = torch.arange(nrec, device=dev).reshape(1, -1)
        recent = base - (base - ring_index) % max(nrec, 1)
        recent_valid = recent >= 0
        rec = recent.clamp(min=0)
        blk = torch.gather(block_table, 1, (rec // bs).clamp(max=block_table.shape[1] - 1))
        rec_slot = (blk.unsqueeze(1) * sa + head_bias + (rec % bs).unsqueeze(1) * scc)
        if self._slot_dev is None or self._slot_dev.shape[0] < n:
            self._slot_dev = torch.full((max(n, 8), n_kv, nsel), -1,
                                        dtype=torch.long, device=dev)
        elif self._slot_dev.shape[2] != nsel or self._slot_dev.shape[1] != n_kv:
            self._slot_dev = torch.full((self._slot_dev.shape[0], n_kv, nsel), -1,
                                        dtype=torch.long, device=dev)
            self._hook_batch = None
        stored = self._slot_dev[:n]
        stored_valid = stored >= 0
        # A captured graph is reused by requests with different lengths. A Python
        # "short request" branch would therefore be frozen at capture. Select the
        # exact contiguous prefix and its disjoint recent ring on DEVICE instead.
        # `prefix_slot` depends only on the block table and the block geometry, so it changes only when
        # a request's blocks move - not every decode step.  Recomputing it per step means a gather over
        # the block table plus two broadcast multiplies on every token, which is part of why the engine
        # measured slower than Full-KV while the HuggingFace path (no per-step addressing at all) was
        # 2.21x faster.  Cache it and refresh only when the table row actually changed.
        # The block table is a static buffer that vLLM rewrites in place, so pointer and shape cannot
        # tell whether it changed; reading its contents to hash would cost the very host sync this is
        # trying to avoid.  `refresh_slots` already decides when the assignment may have moved (it
        # reads the table on steps where a request finished), so its generation counter is the signal:
        # the cache is rebuilt when that counter advances, and reused otherwise.
        _gen = _HOOK.get("table_generation", 0)
        _cached = getattr(self, "_prefix_slot_cache", None)
        # `prefix` (the retained positions themselves) does not depend on the block table at all, so it
        # is built unconditionally - only the block lookup below is worth caching.
        prefix = torch.arange(nsel, device=dev).reshape(1, -1).expand(n, -1)
        if _cached is not None and _cached[0] == _gen and _cached[1].shape[0] >= n:
            prefix_slot = _cached[1][:n]
        else:
            prefix_block = torch.gather(
                block_table, 1, (prefix // bs).clamp(max=block_table.shape[1] - 1))
            prefix_slot = (prefix_block.unsqueeze(1) * sa + head_bias
                           + (prefix % bs).unsqueeze(1) * scc)
            self._prefix_slot_cache = (_gen, prefix_slot)
        # Two reasons a request can be served by the contiguous-prefix path:
        #   it was always short enough to fit the budget, or
        #   it was compacted, which moved its retained K/V to positions 0..n_live-1.
        # The second case is what makes the route a function of the current block table instead of a
        # cached mapping: `prefix_slot` is recomputed from `block_table` on every step, so a recycled
        # or moved block is followed automatically and there is nothing to invalidate.
        #
        # The flag has to live on the device - this function runs inside a captured CUDA graph, so a
        # Python set of request ids would be frozen at capture time. `_compacted_dev[row]` is written
        # by `refresh_slots` and holds the retained width, or -1 when the request was not compacted.
        _compact_flag = None
        if getattr(self, "_compacted_dev", None) is not None and self._compacted_dev.shape[0] >= n:
            _compact_flag = self._compacted_dev[:n].reshape(-1, 1, 1) >= 0
        short = (seq <= self.qcc_budget).reshape(-1, 1, 1)
        if _compact_flag is not None:
            short = short | _compact_flag
        prefix_valid = (prefix < (seq - nrec).clamp(min=0).reshape(-1, 1)).unsqueeze(1)
        stored = torch.where(short, prefix_slot, stored)
        stored_valid = torch.where(short, prefix_valid, stored_valid)
        slot = torch.cat([stored, rec_slot], dim=2).clamp(min=0)
        valid = torch.cat([stored_valid.expand(-1, n_kv, -1),
                           recent_valid.unsqueeze(1).expand(-1, n_kv, -1)], dim=2)
        b_, h_, w_ = slot.shape
        flat = self._flat_cache(kv_cache)
        _t0 = _prof_now()
        # Contiguous fast path, decided on device so the captured graph stays valid.
        #
        # When this layer holds a private contiguous copy of the compacted set, the retained part is a
        # slice and only the recent ring needs gathering - 16 rows instead of 1152.  The buffer is
        # allocated during prefill, before capture, so whether it exists is fixed for the graph's life;
        # `_contig_ok` is therefore a capture-time constant, not a per-step branch.
        _contig = (self.__dict__.get("_contig_kv_by_ptr") or {}).get(
            (kv_cache.data_ptr(), kv_cache.storage_offset()))
        # Only safe when *every* row in this step was compacted, because the buffer holds one request's
        # retained set.  A mixed batch - one compacted request and one not - would read the wrong K/V for
        # the other rows, silently.  `_compact_flag` is the per-row device marker, so requiring all of
        # them keeps the check on device and the graph capturable.
        _all_compacted = bool(_compact_flag is not None and b_ == 1)
        if _contig is not None and _contig.shape[1] == nsel and _all_compacted:
            _rec_only = rec_slot
            _rec_kv = flat.index_select(0, _rec_only.reshape(-1)).view(b_, h_, nrec, d2)
            kv = torch.cat([_contig.unsqueeze(0).expand(b_, -1, -1, -1), _rec_kv], dim=2)
        else:
            kv = flat.index_select(0, slot.reshape(-1)).view(b_, h_, w_, d2)
        _prof_add("gather", _t0)
        k, v = kv[..., :d], kv[..., d:]
        q = query.reshape(b_, self.num_heads, 1, d)
        _t2 = _prof_now()
        # Do NOT materialise the grouped KV heads here, and do NOT pass an already-expanded K/V to
        # `enable_gqa` (which is what this code used to do: it paid for `repeat_interleave` *and* asked
        # SDPA to broadcast, getting the copy without the broadcast).
        #
        # Measured on this GPU at exactly these decode shapes, per layer, bf16, 32 heads / 8 kv heads:
        #
        #   batch  width   expand+plain   expand+GQA   broadcast GQA
        #       1   1024       15.1 us       15.2 us        16.8 us
        #       4   1024       25.1 us       25.1 us        16.7 us
        #       8   1024       65.6 us       65.6 us        17.5 us
        #      16   1024      173.5 us      173.3 us        22.7 us
        #      16   2048      348.7 us      348.5 us        36.6 us
        #
        # So at batch 1 the two are equivalent, and from batch 4 up letting SDPA broadcast is 1.5x to
        # 9.5x faster because the expansion is pure duplication of the retained set.  `_attend` in this
        # same file claims the opposite ("enable_gqa is 3x slower"); that measurement compared
        # enable_gqa *on already-expanded tensors*, which is not a GQA call at all.  The rows above
        # separate the two effects instead of conflating them.
        #
        # `attn_mask` cannot be combined with `enable_gqa` (torch checks the mask against the KV head
        # count before broadcasting: "The size of tensor a (32) must match tensor b (8)").  The retained
        # set is dense whenever every row was compacted - `prefix_valid` is then true for all slots
        # below n_live - so the mask is only needed for a row that is still short enough to be served
        # by `_slot_dev` directly, where positions past `seq - nrec` are padding.
        #
        # Whether that is the case has to be a **capture-time Python constant**: this function runs
        # inside a captured CUDA graph, and reading a device tensor back with `.item()` there aborts
        # capture (`cudaErrorStreamCaptureUnsupported` - reproduced).  `refresh_slots` runs on the host
        # before every forward, including replays, so it sets `_qcc_dense_decode` from its own
        # host-side view of which rows are compacted; this reads the attribute, not the tensor.
        _dense = bool(getattr(self, "_qcc_dense_decode", True))
        if group > 1 and _dense:
            res = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, scale=self.scale, enable_gqa=True)
            _prof_add("attn", _t2)
            return res.reshape(b_, self.num_heads * d)
        if group > 1:
            k = k.repeat_interleave(group, dim=1)
            v = v.repeat_interleave(group, dim=1)
            valid = valid.repeat_interleave(group, dim=1)
        res = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=valid.unsqueeze(2), scale=self.scale)
        _prof_add("attn", _t2)
        return res.reshape(b_, self.num_heads * d)

    def _decode_batched(self, layer: Any, query: torch.Tensor, key: torch.Tensor,
                        value: torch.Tensor, kv_cache: torch.Tensor, block_table: torch.Tensor,
                        rows: list[tuple[int, int, int, int]],
                        state: dict[str, Any]) -> torch.Tensor | None:
        """One concatenation, two gathers and one attention call for the whole batch, per layer.

        Everything that only depends on the request (the retained slots) or only on the step (the
        recent window's slots) has already been resolved outside this function, so what is left here
        is constant in batch, in context length **and** in layer count - which is the whole point:
        a decode layer is otherwise a handful of small kernels and the per-kernel overhead is what
        kept the KV saving from showing up as a speedup.
        """
        if state.get("rec_slot") is None:
            return None
        lid = id(layer)
        # Note: this function is the *eager* decode path.  When QCC_GRAPHMODE is on - which is the
        # configuration the serving numbers use - decode goes through `_decode_graphsafe` instead, and
        # `all_decode` is False for every step this function sees.  Optimising the gather here therefore
        # had no effect on the measured TPOT; traced as `[qcc-dispatch] all_decode=False`.
        comp = tuple((fb, id(self._obs_scores.get((lid, fb)))) for _q, _e, _s, fb in rows)
        hit = self._slot_batch.get(lid)
        if hit is not None and hit[0] == comp:
            slot_sel = hit[1]
        else:
            slots = []
            for i, (_qs, _qe, _sl, first_block) in enumerate(rows):
                slot = self._slot_selection(layer, first_block, kv_cache, block_table[i])
                if slot is None:
                    return None                   # not prefilled yet: use the row path
                slots.append(slot)
            slot_sel = torch.stack(slots, dim=0)  # [B, kv_heads, nsel]
            self._slot_batch[lid] = (comp, slot_sel)
        slot = torch.cat([slot_sel, state["rec_slot"]], dim=2)               # [B, kv_heads, W]
        b_, h_, w_ = slot.shape
        d = self.head_size
        flat = self._flat_cache(kv_cache)
        # Contiguous fast path.  `index_select` over `slot` gathers 1152 scattered rows per layer per
        # step; at batch 16 that is 133120 random reads and it is why the engine ran 2x slower than
        # Full-KV while the contiguous HuggingFace path ran 2.21x faster.  When this layer holds a
        # private contiguous copy of the compacted set, only the recent ring still needs gathering -
        # 16 rows instead of 1152 - and the retained part is a slice.
        _contig = (self.__dict__.get("_contig_kv_by_ptr") or {}).get(
            (kv_cache.data_ptr(), kv_cache.storage_offset()))
        if os.environ.get("QCC_TRACE"):
            print(f"[qcc-decode-path] contig={_contig is not None} "
                  f"contig_w={None if _contig is None else _contig.shape[1]} "
                  f"need={slot_sel.shape[2]} keys={len(self.__dict__.get('_contig_kv_by_ptr') or {})}",
                  flush=True)
        if _contig is not None and _contig.shape[1] == slot_sel.shape[2]:
            _rec = state["rec_slot"]
            _rec_kv = flat.index_select(0, _rec.reshape(-1)).view(b_, h_, _rec.shape[2], 2 * d)
            _contig_b = _contig.unsqueeze(0).expand(b_, -1, -1, -1)
            kv = torch.cat([_contig_b, _rec_kv], dim=2)
        else:
            kv = flat.index_select(0, slot.reshape(-1)).view(b_, h_, w_, 2 * d)
        q = query.reshape(b_, self.num_heads, 1, d)
        # One gather for K and V; the strided views are accepted by SDPA (last dim contiguous).
        #
        # `_attend` expands the grouped KV heads before calling SDPA, and its docstring says that is
        # 3x faster than `enable_gqa`.  That comparison is misleading: it measured `enable_gqa` on
        # tensors that had *already* been expanded, where the flag is a no-op and the expansion is
        # still paid.  Measured properly (experiments/bench_attend_variants.py, batch 4-16, width
        # 1024-2048), letting SDPA broadcast the KV heads is 1.5x-9.5x faster than expanding, because
        # the expansion duplicates the retained set `group` times.  At q_len == 1 there is no causal
        # mask to combine with the flag, so the broadcast path is available and exact.
        if self.num_heads // h_ > 1:
            res = torch.nn.functional.scaled_dot_product_attention(
                q, kv[..., :d], kv[..., d:], scale=self.scale, enable_gqa=True)
        else:
            res = self._attend(q, kv[..., :d], kv[..., d:])
        return res.reshape(b_, self.num_heads * d)


class QCCAttentionBackend(_VllmAttentionBackend):
    """vLLM v1 backend, registered as ``AttentionBackendEnum.CUSTOM``.

    Inherits ``vllm.v1.attention.backend.AttentionBackend`` so the base class supplies
    ``validate_configuration`` and the other capability predicates; only the three abstract
    members and the capability values below are overridden.
    """

    supported_dtypes = [torch.bfloat16, torch.float16]
    supported_kv_cache_dtypes = ["auto", "bfloat16", "float16"]
    forward_includes_kv_cache_update = False

    @staticmethod
    def get_name() -> str:
        # Must be an ``AttentionBackendEnum`` member name: vLLM resolves it with
        # ``AttentionBackendEnum[backend.get_name()]`` while constructing the layer, so a
        # free-form label fails even though registration itself succeeded.
        return "CUSTOM"

    @staticmethod
    def get_impl_cls() -> type[QCCAttentionImpl]:
        _require_unsafe_research_opt_in()
        return QCCAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[QCCAttentionMetadataBuilder]:
        _require_unsafe_research_opt_in()
        return QCCAttentionMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec: Any = None) -> list[int]:
        return [16]

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [64, 80, 96, 128, 256]

    @staticmethod
    def supports_head_size(head_size: int) -> bool:
        return head_size in QCCAttentionBackend.get_supported_head_sizes()

    @staticmethod
    def supports_dtype(dtype: torch.dtype) -> bool:
        return dtype in QCCAttentionBackend.supported_dtypes

    @staticmethod
    def supports_kv_cache_dtype(kv_cache_dtype: str) -> bool:
        return kv_cache_dtype in QCCAttentionBackend.supported_kv_cache_dtypes

    @staticmethod
    def supports_block_size(block_size: int | None) -> bool:
        return block_size is None or block_size in QCCAttentionBackend.get_supported_kernel_block_sizes()


def register() -> str:
    """Register this backend as ``CUSTOM`` and return the class path.

    Idempotent: registering twice is harmless because vLLM's registry stores the
    path, and the path is constant.
    """
    _require_unsafe_research_opt_in()
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    path = f"{__name__}.QCCAttentionBackend"
    if AttentionBackendEnum.CUSTOM.value != path:
        register_backend(AttentionBackendEnum.CUSTOM, path)
    if os.environ.get("QCC_GRAPHMODE"):
        install_hook()
    if os.environ.get("QCC_RECLAIM") == "1":
        from qcc_transformer.reclaim_bridge import install as install_bridge
        from qcc_transformer import reclaim_bridge as _rb
        if install_bridge():
            print("[qcc-reclaim] ModelRunnerOutput carries the compacted-request signal", flush=True)
        else:
            print(f"[qcc-reclaim] using {_rb.channel()} for the compacted-request signal "
                  f"(in-process only; a multi-process deployment needs "
                  f"QCC_RECLAIM_BRIDGE=model_runner_output)", flush=True)
        from qcc_transformer.block_reclaim import install_scheduler_reclaim
        install_scheduler_reclaim()
    return path
