"""Physical-page reclamation that preserves absolute logical positions.

The reclaim path in :mod:`qcc_transformer.block_reclaim` rewrites a request's block table to the
*kept* block indices.  That plan is a **short row**: ``[10, 11, 12, 13]`` with logical pages 0 and
3 kept becomes ``[10, 13]``.  A paged KV cache resolves position ``p`` through
``row[p // block_size]``, so the short row shifts every logical page after the first freed hole:
position 13 now reads ``row[3]``, which is out of range (and position 4 would read ``row[1]``, i.e.
physical block 13 with the wrong offset).  Compaction hides this by moving the retained K/V down,
which is exactly the operation that changed generated tokens in the shipped path.

This module makes the contract explicit and testable, with no GPU and no vLLM dependency:

* a **same-length** row, where a reclaimed logical page is ``None`` (a null block) rather than a
  hole that shortens the row;
* ``resolve(row, position, block_size)`` returns the same ``(physical_block, offset)`` as before
  for every retained position, and ``None`` for a reclaimed page;
* ``freed_block_ids`` and ``bytes_freeable`` account only for blocks that no retained page (and no
  shared page) still references;
* guards reject a plan whose ``request_id``, ``generation``/``epoch``, or row snapshot no longer
  matches the live row, and refuse to reclaim the generation tail, shared pages, or a
  partially-filled last page;
* a page retained for one consumer (query head/layer) is retained for every consumer: the stored
  page set is the **union** across consumers, because native KV pages are shared.

The contract is deliberately pure: :func:`plan_paging` reads a row and returns a plan;
:func:`apply_to_row` validates freshness and returns a new row; nothing is mutated in place.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

import torch

__all__ = [
    "BlockId",
    "PagingInvariantError",
    "PagingPlan",
    "StalePagingPlan",
    "apply_to_row",
    "is_null_block",
    "kv_page_bytes",
    "plan_paging",
    "resolve",
    "short_row_bug_demo",
]

#: A block-table entry: a non-negative physical block id, or ``None`` for a null (dead) page.
BlockId = int | None


class PagingInvariantError(ValueError):
    """The inputs or the plan violate a hard paging invariant."""


class StalePagingPlan(PagingInvariantError):
    """The plan was built against a different request/generation/row than the one supplied."""


# --------------------------------------------------------------------------- #
# small coercion helpers
# --------------------------------------------------------------------------- #

def _is_null(value: Any) -> bool:
    """Whether a row entry is a null block (``None`` or a negative sentinel such as ``-1``)."""
    if value is None:
        return True
    try:
        return int(value) < 0
    except (TypeError, ValueError):
        return False


def is_null_block(value: Any) -> bool:
    """Public spelling of :func:`_is_null`, for callers that inspect a rewritten row."""
    return _is_null(value)


def _normalise_row(row: Sequence[BlockId] | torch.Tensor) -> tuple[BlockId, ...]:
    """A row as an immutable tuple of non-negative ints / ``None``.

    Negative ids are accepted as the conventional null sentinel and normalised to ``None``, so
    a caller may pass either representation and still compare snapshots.
    """
    if isinstance(row, torch.Tensor):
        values = row.detach().cpu().reshape(-1).tolist()
    else:
        try:
            values = list(row)
        except TypeError as exc:  # pragma: no cover - defensive
            raise PagingInvariantError(f"row is not a sequence: {type(row).__name__}") from exc
    out: list[BlockId] = []
    for value in values:
        if value is None:
            out.append(None)
            continue
        try:
            block = int(value)
        except (TypeError, ValueError) as exc:
            raise PagingInvariantError(f"row entry {value!r} is not an int or None") from exc
        out.append(None if block < 0 else block)
    return tuple(out)


def _as_positions(source: Any) -> list[int]:
    """Positions from a position list, a ``-1``-padded selection, or a boolean mask."""
    if isinstance(source, torch.Tensor):
        flat = source.detach().cpu().reshape(-1)
        if flat.dtype == torch.bool:
            return [int(i) for i in torch.nonzero(flat, as_tuple=False).reshape(-1).tolist()]
        values: list[Any] = flat.tolist()
    else:
        if source is None:
            return []
        try:
            values = list(source)
        except TypeError as exc:  # pragma: no cover - defensive
            raise PagingInvariantError(
                f"positions are not a sequence: {type(source).__name__}") from exc
    if values and all(isinstance(v, bool) for v in values):
        return [i for i, keep in enumerate(values) if keep]
    out: list[int] = []
    for value in values:
        if value is None:
            continue
        try:
            position = int(value)
        except (TypeError, ValueError) as exc:
            raise PagingInvariantError(f"position {value!r} is not an int") from exc
        if position >= 0:                       # -1 is selection padding, not a position
            out.append(position)
    return out


def _validate_positions(positions: Iterable[int], seq_len: int, what: str) -> set[int]:
    out = set()
    for position in positions:
        if seq_len <= 0 or position >= seq_len:
            raise PagingInvariantError(
                f"{what}: position {position} is outside [0, {seq_len})")
        out.add(position)
    return out


def kv_page_bytes(block_size: int, *, num_layers: int, num_kv_heads: int, head_dim: int,
                  dtype_bytes: int = 2) -> int:
    """Bytes held by one physical KV page: K **and** V for every layer and native KV head.

    ``dtype_bytes=2`` is fp16/bf16; use 1 for int8 and 4 for fp32.  The value is informational
    for the plan (the allocator owns the real number); it exists so ``bytes_freeable`` is not
    silently zero in tests and experiments.
    """
    if min(block_size, num_layers, num_kv_heads, head_dim, dtype_bytes) <= 0:
        raise PagingInvariantError("kv_page_bytes needs positive dimensions")
    return int(2 * num_layers * num_kv_heads * block_size * head_dim * dtype_bytes)


# --------------------------------------------------------------------------- #
# the plan
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PagingPlan:
    """A same-length block-table rewrite plus the blocks it makes freeable.

    ``logical_to_physical`` always has exactly the input row's length.  A retained logical page
    keeps its original physical id; a reclaimed page is ``None``.  Keeping the length is the
    correctness property: every retained logical position still resolves through its original
    page index and offset, without moving any K/V.
    """

    request_id: str
    generation: int
    epoch: int
    block_size: int
    row_snapshot: tuple[BlockId, ...]
    logical_to_physical: tuple[BlockId, ...]
    freed_block_ids: tuple[int, ...]
    bytes_freeable: int
    block_bytes: int
    union_consumers: tuple[str, ...]
    consumer_pages: Mapping[str, tuple[int, ...]]
    shared_block_ids: tuple[int, ...]
    generation_tail_page_indices: tuple[int, ...]
    partial_last_page_index: int | None
    seq_len: int
    prompt_pages: int
    protect_partial_last_page: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.block_size <= 0:
            raise PagingInvariantError(f"block_size must be positive, got {self.block_size}")
        if len(self.logical_to_physical) != len(self.row_snapshot):
            raise PagingInvariantError(
                "plan changed the block-table row length: "
                f"{len(self.row_snapshot)} -> {len(self.logical_to_physical)}")
        retained_ids = set()
        for page, block in enumerate(self.logical_to_physical):
            if block is None:
                continue
            block = int(block)
            if block < 0:
                raise PagingInvariantError(
                    f"page {page}: retained block id must be non-negative, got {block}")
            if block != self.row_snapshot[page]:
                raise PagingInvariantError(
                    f"page {page}: retained block {block} differs from row snapshot "
                    f"{self.row_snapshot[page]!r} (a plan must not move data)")
            retained_ids.add(block)
        if len(set(self.freed_block_ids)) != len(self.freed_block_ids):
            raise PagingInvariantError("freed_block_ids contains duplicates")
        if any(block < 0 for block in self.freed_block_ids):
            raise PagingInvariantError("freed_block_ids contains a negative id")
        overlap = retained_ids & set(self.freed_block_ids)
        if overlap:
            raise PagingInvariantError(
                f"blocks {sorted(overlap)} are both retained and freed")
        if self.bytes_freeable < 0:
            raise PagingInvariantError("bytes_freeable must be non-negative")
        if self.bytes_freeable != len(self.freed_block_ids) * self.block_bytes:
            raise PagingInvariantError(
                "bytes_freeable does not equal freed blocks * block_bytes: "
                f"{self.bytes_freeable} != {len(self.freed_block_ids)} * {self.block_bytes}")

    # -- derived views ------------------------------------------------------ #

    @property
    def num_pages(self) -> int:
        return len(self.logical_to_physical)

    @property
    def retained_pages(self) -> tuple[int, ...]:
        """Logical page indices whose row entry is non-null after the rewrite."""
        return tuple(i for i, block in enumerate(self.logical_to_physical) if block is not None)

    @property
    def dead_pages(self) -> tuple[int, ...]:
        """Logical page indices rewritten to null (some may share a retained block)."""
        return tuple(i for i, block in enumerate(self.logical_to_physical) if block is None)

    @property
    def num_freed_pages(self) -> int:
        return len(self.freed_block_ids)

    @property
    def union_pages(self) -> tuple[int, ...]:
        """The physical page set every consumer agrees on (the retained pages)."""
        return self.retained_pages

    # -- guards ------------------------------------------------------------- #

    def assert_fresh(self, *, request_id: str | None = None, generation: int | None = None,
                     row: Sequence[BlockId] | torch.Tensor | None = None) -> None:
        """Reject a plan that no longer describes the live request state.

        Raises :class:`StalePagingPlan` when any supplied identity differs.  ``apply_to_row``
        calls this with the row, so a rewritten/late plan cannot silently null live pages.
        """
        if request_id is not None and str(request_id) != self.request_id:
            raise StalePagingPlan(
                f"stale plan: request_id {self.request_id!r} != live {request_id!r}")
        if generation is not None and int(generation) != self.generation:
            raise StalePagingPlan(
                f"stale plan: generation {self.generation} != live {int(generation)}")
        if row is not None:
            live = _normalise_row(row)
            if len(live) != len(self.row_snapshot):
                raise StalePagingPlan(
                    "stale plan: row length changed "
                    f"{len(self.row_snapshot)} -> {len(live)}")
            if live != self.row_snapshot:
                first = next(i for i, (a, b) in enumerate(zip(self.row_snapshot, live))
                             if a != b)
                raise StalePagingPlan(
                    "stale plan: row snapshot mismatch at page "
                    f"{first} (plan {self.row_snapshot[first]!r}, live {live[first]!r})")

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly view for logs and experiment artifacts."""
        return {
            "request_id": self.request_id,
            "generation": self.generation,
            "epoch": self.epoch,
            "block_size": self.block_size,
            "row_snapshot": list(self.row_snapshot),
            "logical_to_physical": list(self.logical_to_physical),
            "freed_block_ids": list(self.freed_block_ids),
            "bytes_freeable": self.bytes_freeable,
            "block_bytes": self.block_bytes,
            "union_consumers": list(self.union_consumers),
            "consumer_pages": {name: list(pages)
                               for name, pages in self.consumer_pages.items()},
            "shared_block_ids": list(self.shared_block_ids),
            "generation_tail_page_indices": list(self.generation_tail_page_indices),
            "partial_last_page_index": self.partial_last_page_index,
            "seq_len": self.seq_len,
            "prompt_pages": self.prompt_pages,
            "num_pages": self.num_pages,
            "retained_pages": list(self.retained_pages),
            "dead_pages": list(self.dead_pages),
            "num_freed_pages": self.num_freed_pages,
            "metadata": dict(self.metadata),
        }


# --------------------------------------------------------------------------- #
# planning
# --------------------------------------------------------------------------- #

def plan_paging(
    row: Sequence[BlockId] | torch.Tensor,
    block_size: int,
    *,
    request_id: str,
    generation: int,
    live_positions: Sequence[int] | torch.Tensor | None = None,
    live_mask: Sequence[bool] | torch.Tensor | None = None,
    selection: Sequence[int] | torch.Tensor | None = None,
    mandatory_positions: Sequence[int] | torch.Tensor = (),
    consumers: Mapping[str, Sequence[int] | torch.Tensor] | None = None,
    shared_pages: Iterable[int] = (),
    generation_tail_pages: int = 0,
    seq_len: int | None = None,
    protect_partial_last_page: bool = True,
    block_bytes: int | None = None,
    num_layers: int | None = None,
    num_kv_heads: int | None = None,
    head_dim: int | None = None,
    dtype_bytes: int = 2,
    epoch: int | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> PagingPlan:
    """Plan a same-length block-table rewrite for one request.

    Parameters
    ----------
    row:
        The request's block-table row: one physical block id per logical page, in logical order.
        ``None`` / negative entries are already-null pages.
    block_size:
        Tokens per physical page.  Positions are resolved as ``row[p // block_size]``.
    request_id, generation:
        Identity of the request state the plan is valid for.  ``apply_to_row`` and
        :meth:`PagingPlan.assert_fresh` reject a stale pair.
    live_positions / live_mask / selection:
        The positions decode will still read.  ``selection`` may be ``-1`` padded; a **boolean**
        sequence is treated as a mask.  These sources are unioned, so callers may pass more than
        one.  At least one live position is required per retained page that is not protected.
    mandatory_positions:
        Sinks/recent/evidence positions.  They are always retained, and a mandatory page that
        overflows the row raises rather than being dropped.
    consumers:
        Optional ``{consumer_name: positions}`` map, e.g. ``{"layer3/head7": ...}``.  The stored
        page set is the union across consumers: a page needed by any query head is kept for the
        whole native KV group, and the plan records each consumer's required pages.  Scoring must
        not average query heads before taking this union.
    shared_pages:
        Physical block ids shared with another request (e.g. a prefix-cache page).  Their logical
        pages are retained and the ids are never freed, even when no live position names them.
    generation_tail_pages:
        Protect the last ``k`` logical pages of the row: generation appends into them, so a plan
        that frees them races the next decode step.  ``k=0`` disables the guard.
    seq_len:
        Number of logical positions actually filled.  Defaults to ``len(row) * block_size``.
        Positions past ``seq_len`` are treated as generation-owned and are never freed; a
        partially-filled last prompt page is protected when ``protect_partial_last_page`` is true.
    block_bytes:
        Bytes per physical page.  When omitted it is derived from
        ``num_layers``/``num_kv_heads``/``head_dim``/``dtype_bytes`` when those are supplied,
        otherwise ``bytes_freeable`` is 0.
    epoch:
        Scheduler-side ordering token; defaults to ``generation``.  It is recorded and checked by
        callers that track it separately.

    Returns
    -------
    PagingPlan
        ``logical_to_physical`` has the same length as ``row``; ``freed_block_ids`` are unique and
        disjoint from every retained block; ``bytes_freeable`` is
        ``len(freed_block_ids) * block_bytes``.
    """
    if block_size <= 0:
        raise PagingInvariantError(f"block_size must be positive, got {block_size}")
    if generation < 0:
        raise PagingInvariantError(f"generation must be non-negative, got {generation}")
    if generation_tail_pages < 0:
        raise PagingInvariantError(
            f"generation_tail_pages must be non-negative, got {generation_tail_pages}")
    row_snapshot = _normalise_row(row)
    n_pages = len(row_snapshot)

    if seq_len is None:
        if live_mask is not None:
            seq_len = len(live_mask) if not isinstance(live_mask, torch.Tensor) \
                else int(live_mask.reshape(-1).numel())
        else:
            seq_len = n_pages * block_size
    seq_len = int(seq_len)
    if seq_len < 0:
        raise PagingInvariantError(f"seq_len must be non-negative, got {seq_len}")
    if seq_len > n_pages * block_size:
        raise PagingInvariantError(
            f"seq_len {seq_len} exceeds row capacity {n_pages * block_size}")
    prompt_pages = (seq_len + block_size - 1) // block_size

    # ---- live / mandatory / consumer positions ---- #
    positions: set[int] = set()
    positions |= _validate_positions(_as_positions(live_positions), seq_len, "live_positions")
    positions |= _validate_positions(_as_positions(selection), seq_len, "selection")
    if live_mask is not None:
        mask_positions = _as_positions(live_mask)
        positions |= _validate_positions(mask_positions, seq_len, "live_mask")
    mandatory = _validate_positions(_as_positions(mandatory_positions), seq_len,
                                     "mandatory_positions")

    consumer_map: dict[str, tuple[int, ...]] = {}
    if consumers:
        for name in sorted(consumers):
            consumer_positions = _validate_positions(
                _as_positions(consumers[name]), seq_len, f"consumer {name!r}")
            consumer_map[str(name)] = tuple(sorted({p // block_size for p in consumer_positions}))

    live_pages = {p // block_size for p in positions}
    mandatory_pages = {p // block_size for p in mandatory}
    consumer_pages = {name: set(pages) for name, pages in consumer_map.items()}
    consumer_page_union: set[int] = set()
    for pages in consumer_pages.values():
        consumer_page_union |= pages

    # ---- protected pages ---- #
    protected: set[int] = set()
    if generation_tail_pages > 0:
        protected |= set(range(max(0, n_pages - generation_tail_pages), n_pages))
    # Anything past the filled prompt is generation-owned capacity.
    protected |= set(range(prompt_pages, n_pages))
    partial_last_page_index: int | None = None
    if protect_partial_last_page and seq_len > 0 and seq_len % block_size != 0:
        partial_last_page_index = prompt_pages - 1
        protected.add(partial_last_page_index)
    shared_ids = {int(block) for block in shared_pages if int(block) >= 0}
    for page, block in enumerate(row_snapshot):
        if block is not None and block in shared_ids:
            protected.add(page)

    # A live/mandatory page must physically exist: a null entry there cannot preserve the
    # position, and silently dropping it would be the short-row bug in a different disguise.
    for page in sorted(live_pages | mandatory_pages | consumer_page_union):
        if page >= n_pages:
            raise PagingInvariantError(f"live page {page} is outside the row")
        if row_snapshot[page] is None:
            raise PagingInvariantError(
                f"live/mandatory/consumer positions resolve to null block at logical page "
                f"{page}")

    retained_pages = live_pages | mandatory_pages | consumer_page_union | protected
    logical_to_physical: list[BlockId] = [
        row_snapshot[page] if page in retained_pages else None
        for page in range(n_pages)
    ]
    retained_ids = {block for block in logical_to_physical if block is not None}

    # Dead pages may repeat a retained id (aliasing); never free a block still referenced.
    free_ids: set[int] = set()
    for page, block in enumerate(row_snapshot):
        if logical_to_physical[page] is not None:
            continue
        if block is None or block in retained_ids or block in shared_ids:
            continue
        free_ids.add(block)
    freed_block_ids = tuple(sorted(free_ids))

    if block_bytes is None:
        if num_layers is not None and num_kv_heads is not None and head_dim is not None:
            block_bytes = kv_page_bytes(block_size, num_layers=int(num_layers),
                                        num_kv_heads=int(num_kv_heads),
                                        head_dim=int(head_dim), dtype_bytes=int(dtype_bytes))
        else:
            block_bytes = 0
    block_bytes = int(block_bytes)
    if block_bytes < 0:
        raise PagingInvariantError(f"block_bytes must be non-negative, got {block_bytes}")

    return PagingPlan(
        request_id=str(request_id),
        generation=int(generation),
        epoch=int(generation if epoch is None else epoch),
        block_size=int(block_size),
        row_snapshot=row_snapshot,
        logical_to_physical=tuple(logical_to_physical),
        freed_block_ids=freed_block_ids,
        bytes_freeable=len(freed_block_ids) * block_bytes,
        block_bytes=block_bytes,
        union_consumers=tuple(consumer_map),
        consumer_pages=MappingProxyType(consumer_map),
        shared_block_ids=tuple(sorted(shared_ids)),
        generation_tail_page_indices=tuple(
            range(max(0, n_pages - generation_tail_pages), n_pages)
            if generation_tail_pages > 0 else ()),
        partial_last_page_index=partial_last_page_index,
        seq_len=seq_len,
        prompt_pages=prompt_pages,
        protect_partial_last_page=bool(protect_partial_last_page),
        metadata=MappingProxyType(dict(metadata or {})),
    )


# --------------------------------------------------------------------------- #
# applying and resolving
# --------------------------------------------------------------------------- #

def apply_to_row(row: Sequence[BlockId] | torch.Tensor, plan: PagingPlan, *,
                 request_id: str | None = None,
                 generation: int | None = None) -> list[BlockId]:
    """Return a new same-length row for ``plan`` after checking it is still fresh.

    The input row is not mutated.  The function refuses (``StalePagingPlan``) when
    ``request_id``/``generation`` or the row snapshot differ from the plan, and
    (``PagingInvariantError``) when the plan would change a retained block rather than only
    nulling dead pages.
    """
    plan.assert_fresh(request_id=request_id, generation=generation, row=row)
    live = _normalise_row(row)
    if len(live) != len(plan.logical_to_physical):
        raise StalePagingPlan(
            "stale plan: row length changed "
            f"{len(plan.logical_to_physical)} -> {len(live)}")
    new_row: list[BlockId] = []
    for page, (before, after) in enumerate(zip(live, plan.logical_to_physical)):
        if after is not None and after != before:
            raise PagingInvariantError(
                f"page {page}: plan would move block {before!r} to {after!r}; "
                "a paging plan may only null dead pages")
        new_row.append(after)
    return new_row


def resolve(row: Sequence[BlockId] | torch.Tensor, position: int,
            block_size: int) -> tuple[int, int] | None:
    """Resolve an absolute logical position through a (possibly nulled) block-table row.

    Returns ``(physical_block_id, offset_in_block)`` for a retained page and ``None`` for a
    reclaimed/dead page.  The **page index is not recomputed from the retained set**: it is
    ``position // block_size`` into the same-length row, which is what keeps a scattered rewrite
    position-preserving.  A position outside the row raises ``IndexError`` because that is a
    caller error, not a dead page.
    """
    if block_size <= 0:
        raise PagingInvariantError(f"block_size must be positive, got {block_size}")
    if position < 0:
        raise PagingInvariantError(f"position must be non-negative, got {position}")
    live = _normalise_row(row)
    page = position // block_size
    if page >= len(live):
        raise IndexError(
            f"position {position} needs logical page {page}, but the row has "
            f"{len(live)} pages; a short row shifts logical indices")
    block = live[page]
    if block is None:
        return None
    return int(block), int(position % block_size)


def short_row_bug_demo() -> dict[str, Any]:
    """Reproduce the short-row bug on the plan's canonical example.

    ``row=[10, 11, 12, 13]``, ``block_size=4``, keep logical pages 0 and 3.  The old
    ``plan_scattered_reclaim`` returns ``new_block_table_row=[10, 13]``.  Position 13 must
    resolve to physical block 13 at offset 1; in the short row it indexes ``row[3]`` and raises.
    The same-length plan keeps ``[10, None, None, 13]`` and resolves correctly.
    """
    row = [10, 11, 12, 13]
    block_size = 4
    keep_positions = [0, 1, 12, 13]
    plan = plan_paging(row, block_size, request_id="demo", generation=7,
                       live_positions=keep_positions, seq_len=16, block_bytes=4096)
    new_row = apply_to_row(row, plan, request_id="demo", generation=7)
    fixed = resolve(new_row, 13, block_size)

    short_row = [row[page] for page in (0, 3)]           # [10, 13], the old plan's row
    short_error: str | None = None
    short_result: tuple[int, int] | None = None
    try:
        short_result = resolve(short_row, 13, block_size)
    except Exception as exc:                              # noqa: BLE001 - demonstration
        short_error = f"{type(exc).__name__}: {exc}"

    # What the short row would return if it did not first go out of range: position 4 (logical
    # page 1) reads short_row[1] == 13, i.e. a different logical page's physical block.
    shifted = resolve(short_row, 4, block_size) if len(short_row) > 1 else None

    return {
        "row": row,
        "block_size": block_size,
        "kept_logical_pages": [0, 3],
        "old_short_row": short_row,
        "new_same_length_row": new_row,
        "position": 13,
        "fixed_resolution": fixed,
        "short_row_result": short_result,
        "short_row_error": short_error,
        "position_4_after_shift": shifted,
        "freed_block_ids": list(plan.freed_block_ids),
        "bytes_freeable": plan.bytes_freeable,
        "length_preserved": len(new_row) == len(row),
    }
