"""Migrate the legacy short-row reclaim plan onto the same-length paging contract.

Why this file exists
--------------------
:func:`qcc_transformer.block_reclaim.plan_scattered_reclaim` rewrites a request's block table to the
*kept* logical page indices::

    row = [10, 11, 12, 13], block_size = 4, keep logical pages {0, 3}
    plan["kept_block_indices"]    = [0, 3]
    plan["new_block_table_row"]   = [0, 3]        # a two-entry row for a four-page request

A paged cache resolves absolute position ``p`` through ``block_table[p // block_size]``.  With the
short row, position 13 (logical page 3) reads ``short_row[3]`` of a two-entry row and raises
``IndexError``; position 4 (logical page 1, a dead page) reads ``short_row[1]`` and silently returns
physical block 3 at offset 0 -- a different logical page's data.  The bug is not that the rewrite
frees the wrong blocks; it is that it changes the *index* of every page after the first dead one.

:mod:`qcc_transformer.paging` states the correct contract: a row that keeps its length, with
``None`` for a reclaimed page, so ``position // block_size`` still names the original logical
page.
:func:`qcc_transformer.paging.plan_paging` produces that plan directly.  This module is the
**compatibility/wiring layer** for the plans that already exist in artifacts and in the shipped
``reclaim_scattered_blocks`` path:

* :func:`from_short_row_plan` reconstructs the same-length row (dead page -> ``None``) from a legacy
  short-row plan plus the original row, and exposes ``resolve()`` through the same-length row;
* :func:`from_short_row` does the same for a literal short row (e.g. ``[10, 13]``) by matching its
  physical block ids back to logical pages;
* :func:`migrate_scattered_reclaim` runs the old planner and converts its output in one call;
* :func:`apply_short_row_legacy` keeps the old short-row behaviour available for callers that have
  not migrated.  It is **deprecated**, emits :class:`DeprecationWarning`, and documents that it
  reproduces the index shift.

Migration notes
---------------
* ``qcc_transformer/block_reclaim.py`` is deliberately **not** modified.  This module only imports
  ``plan_scattered_reclaim``/``live_positions``; the legacy plan dict stays byte-for-byte the same.
* New code should call :func:`qcc_transformer.paging.plan_paging` (or ``PagingPlan``) directly.  Use
  this layer only to consume old plans/artifacts or to bridge a caller that still expects a short
  row.
* The reconstructed plan can be promoted to the full contract with
  :meth:`ReclaimPagingPlan.to_paging_plan`; that object is a real
  :class:`qcc_transformer.paging.PagingPlan` and therefore passes the same length/null/freed-block
  invariants, including the "a plan may only null pages, never move a block" check in
  :func:`qcc_transformer.paging.apply_to_row`.
* Legacy plans free a *block id per dead page*.  When two logical pages alias the same physical
  block (prefix sharing), freeing it would pull the block out from under the retained page.  The
  reconstructed plan only frees a dead page's block when no retained page still references it, which
  is stricter (and safer) than the old wiring.

Canonical example (used by the tests)::

    >>> from qcc_transformer.paging_reclaim import from_short_row_plan
    >>> legacy = {"mode": "block_table_rewrite", "seq_len": 16, "block_size": 4,
    ...           "num_blocks_total": 4, "kept_block_indices": [0, 3],
    ...           "dead_block_indices": [1, 2], "new_block_table_row": [0, 3]}
    >>> plan = from_short_row_plan(legacy, row=[10, 11, 12, 13], block_size=4)
    >>> plan.same_length_row
    [10, None, None, 13]
    >>> plan.resolve(13)
    (13, 1)
    >>> plan.resolve(4) is None
    True
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

from qcc_transformer.block_reclaim import plan_scattered_reclaim
from qcc_transformer.paging import (
    BlockId,
    PagingInvariantError,
    PagingPlan,
    _normalise_row,
    resolve,
)

__all__ = [
    "LegacyShortRowPlanError",
    "ReclaimPagingPlan",
    "apply_short_row_legacy",
    "from_short_row",
    "from_short_row_plan",
    "migrate_scattered_reclaim",
    "resolve_short_row_plan",
    "short_row_length_shift_demo",
]

#: Words that mark a recorded hash as an *observation* of a moving branch rather than a pin.  The
#: distinction matters for :mod:`baselines.lock_registry` too, so keep the spelling aligned there.
_OBSERVED_MARKERS = (
    "head observed",
    "observed head",
    "not necessarily the paper's commit",
)


class LegacyShortRowPlanError(PagingInvariantError):
    """A short-row plan cannot be reconciled with the row it claims to rewrite."""


def _int_list(values: Iterable[Any], what: str) -> tuple[int, ...]:
    """Non-negative ints from an iterable, rejecting duplicates and booleans."""
    out: list[int] = []
    for value in values:
        if isinstance(value, bool) or value is None:
            raise LegacyShortRowPlanError(f"{what}: {value!r} is not a page index")
        try:
            index = int(value)
        except (TypeError, ValueError) as exc:
            raise LegacyShortRowPlanError(f"{what}: {value!r} is not a page index") from exc
        if index < 0:
            raise LegacyShortRowPlanError(f"{what}: page index must be non-negative, got {index}")
        out.append(index)
    if len(set(out)) != len(out):
        duplicates = sorted({index for index in out if out.count(index) > 1})
        raise LegacyShortRowPlanError(f"{what}: duplicate page indices {duplicates}")
    return tuple(out)


def _partition(kept: tuple[int, ...], dead: tuple[int, ...], n_prompt_pages: int,
               what: str) -> None:
    if set(kept) & set(dead):
        raise LegacyShortRowPlanError(
            f"{what}: pages {sorted(set(kept) & set(dead))} are both kept and dead")
    covered = set(kept) | set(dead)
    expected = set(range(n_prompt_pages))
    if covered != expected:
        missing = sorted(expected - covered)
        extra = sorted(covered - expected)
        raise LegacyShortRowPlanError(
            f"{what}: kept+dead pages must partition [0, {n_prompt_pages}); "
            f"missing={missing[:8]}, outside={extra[:8]}")


@dataclass(frozen=True)
class ReclaimPagingPlan:
    """A legacy short-row plan expressed as a length-preserving row.

    ``logical_to_physical`` has exactly the length of ``row_snapshot``.  Retained logical pages keep
    their original physical id; reclaimed pages are ``None``.  ``resolve(position)`` therefore
    returns the same ``(physical_block, offset)`` the pre-reclaim row returned for every live
    position, and ``None`` for a dead page -- never an out-of-range index.
    """

    request_id: str
    generation: int
    block_size: int
    row_snapshot: tuple[BlockId, ...]
    logical_to_physical: tuple[BlockId, ...]
    kept_pages: tuple[int, ...]
    dead_pages: tuple[int, ...]
    freed_block_ids: tuple[int, ...]
    legacy_short_row: tuple[int, ...]
    seq_len: int
    prompt_pages: int
    source: str = "plan_scattered_reclaim"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.block_size <= 0:
            raise LegacyShortRowPlanError(
                f"block_size must be positive, got {self.block_size}")
        if self.generation < 0:
            raise LegacyShortRowPlanError(
                f"generation must be non-negative, got {self.generation}")
        if len(self.logical_to_physical) != len(self.row_snapshot):
            raise LegacyShortRowPlanError(
                "reconstructed row changed length: "
                f"{len(self.row_snapshot)} -> {len(self.logical_to_physical)}")
        if self.seq_len < 0:
            raise LegacyShortRowPlanError(f"seq_len must be non-negative, got {self.seq_len}")
        if self.seq_len > len(self.row_snapshot) * self.block_size:
            raise LegacyShortRowPlanError(
                f"seq_len {self.seq_len} exceeds row capacity "
                f"{len(self.row_snapshot) * self.block_size}")
        if self.prompt_pages != (self.seq_len + self.block_size - 1) // self.block_size:
            raise LegacyShortRowPlanError(
                f"prompt_pages {self.prompt_pages} != ceil(seq_len/block_size)")
        for page, block in enumerate(self.logical_to_physical):
            if block is None:
                if page not in self.dead_pages:
                    raise LegacyShortRowPlanError(
                        f"page {page} is null but not listed as dead")
                continue
            if page not in self.kept_pages:
                raise LegacyShortRowPlanError(
                    f"page {page} is non-null but not listed as kept")
            if int(block) < 0:
                raise LegacyShortRowPlanError(
                    f"page {page}: retained block must be non-negative, got {block}")
            if int(block) != self.row_snapshot[page]:
                raise LegacyShortRowPlanError(
                    f"page {page}: reconstructed block {block} differs from row snapshot "
                    f"{self.row_snapshot[page]!r}; a rewrite must not move data")
        for page in self.kept_pages:
            if page >= len(self.row_snapshot):
                raise LegacyShortRowPlanError(f"kept page {page} is outside the row")
            if self.logical_to_physical[page] is None:
                raise LegacyShortRowPlanError(f"kept page {page} is null")
        for page in self.dead_pages:
            if page >= len(self.row_snapshot):
                raise LegacyShortRowPlanError(f"dead page {page} is outside the row")
            if self.logical_to_physical[page] is not None:
                raise LegacyShortRowPlanError(f"dead page {page} is not null")
        retained_ids = {int(block) for block in self.logical_to_physical if block is not None}
        overlap = retained_ids & set(self.freed_block_ids)
        if overlap:
            raise LegacyShortRowPlanError(
                f"blocks {sorted(overlap)} are both retained and freed")
        if any(block < 0 for block in self.freed_block_ids):
            raise LegacyShortRowPlanError("freed_block_ids contains a negative id")
        if len(set(self.freed_block_ids)) != len(self.freed_block_ids):
            raise LegacyShortRowPlanError("freed_block_ids contains duplicates")

    # -- derived views ------------------------------------------------------ #

    @property
    def same_length_row(self) -> list[BlockId]:
        """The reconstructed block-table row (dead pages are ``None``)."""
        return list(self.logical_to_physical)

    @property
    def num_pages(self) -> int:
        return len(self.logical_to_physical)

    @property
    def num_freed_blocks(self) -> int:
        return len(self.freed_block_ids)

    def resolve(self, position: int) -> tuple[int, int] | None:
        """Resolve an absolute logical position through the same-length row.

        Returns ``(physical_block, offset)`` for a retained page and ``None`` for a dead page.
        A position outside the row raises ``IndexError`` (caller error), never a silent shift.
        """
        return resolve(self.logical_to_physical, position, self.block_size)

    def positions_for_page(self, page: int) -> range:
        """Every absolute position that belongs to logical ``page``."""
        if page < 0 or page >= self.num_pages:
            raise LegacyShortRowPlanError(f"page {page} is outside the row")
        return range(page * self.block_size, (page + 1) * self.block_size)

    def to_paging_plan(self, *, block_bytes: int = 0, epoch: int | None = None) -> PagingPlan:
        """Promote to the full :class:`qcc_transformer.paging.PagingPlan` contract.

        The promoted plan keeps the same length and the same retained blocks; ``freed_block_ids``
        are the blocks no retained page references.  ``block_bytes`` defaults to 0 because the
        legacy plan does not carry a page size; pass the real value to get ``bytes_freeable``.
        """
        block_bytes = int(block_bytes)
        if block_bytes < 0:
            raise LegacyShortRowPlanError(f"block_bytes must be non-negative, got {block_bytes}")
        return PagingPlan(
            request_id=self.request_id,
            generation=self.generation,
            epoch=int(self.generation if epoch is None else epoch),
            block_size=self.block_size,
            row_snapshot=self.row_snapshot,
            logical_to_physical=self.logical_to_physical,
            freed_block_ids=self.freed_block_ids,
            bytes_freeable=len(self.freed_block_ids) * block_bytes,
            block_bytes=block_bytes,
            union_consumers=(),
            consumer_pages=MappingProxyType({}),
            shared_block_ids=(),
            generation_tail_page_indices=(),
            partial_last_page_index=None,
            seq_len=self.seq_len,
            prompt_pages=self.prompt_pages,
            protect_partial_last_page=False,
            metadata=MappingProxyType({"source": self.source, **dict(self.metadata)}),
        )

    def apply(self) -> list[BlockId]:
        """Return the same-length row this plan describes (the input row is not mutated)."""
        return self.same_length_row

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly view for logs, artifacts, and migration audits."""
        return {
            "request_id": self.request_id,
            "generation": self.generation,
            "block_size": self.block_size,
            "seq_len": self.seq_len,
            "prompt_pages": self.prompt_pages,
            "row_snapshot": list(self.row_snapshot),
            "logical_to_physical": list(self.logical_to_physical),
            "same_length_row": self.same_length_row,
            "kept_pages": list(self.kept_pages),
            "dead_pages": list(self.dead_pages),
            "freed_block_ids": list(self.freed_block_ids),
            "legacy_short_row": list(self.legacy_short_row),
            "source": self.source,
            "metadata": dict(self.metadata),
        }


def _freed_blocks(row: Sequence[BlockId], logical_to_physical: Sequence[BlockId],
                  dead_pages: Sequence[int]) -> tuple[int, ...]:
    """Blocks safe to free: named by a dead page, referenced by no retained page."""
    retained = {int(block) for block in logical_to_physical if block is not None}
    freed: set[int] = set()
    for page in dead_pages:
        block = row[page]
        if block is None or int(block) in retained:
            continue
        freed.add(int(block))
    return tuple(sorted(freed))


def from_short_row_plan(short_plan: Mapping[str, Any], row: Sequence[BlockId], *,
                        block_size: int | None = None, request_id: str | None = None,
                        generation: int = 0, seq_len: int | None = None,
                        source: str = "plan_scattered_reclaim",
                        metadata: Mapping[str, Any] | None = None) -> ReclaimPagingPlan:
    """Reconstruct a length-preserving plan from a legacy short-row plan and the original row.

    Parameters
    ----------
    short_plan:
        The dict returned by :func:`qcc_transformer.block_reclaim.plan_scattered_reclaim` (or an
        equivalent artifact record).  Required keys: ``kept_block_indices`` and
        ``dead_block_indices``; ``block_size``, ``seq_len``, and ``num_blocks_total`` are read when
        present.  ``new_block_table_row`` is accepted as either the kept *logical* page indices
        (what the old planner returns) or the kept pages' *physical* block ids (what a caller may
        have persisted), and is validated against the row.
    row:
        The request's original block-table row: one physical block id per logical page, in logical
        order.  ``None`` / negative entries are already-null pages.  The reconstructed row has
        exactly this length; pages past the prompt (generation capacity) are left untouched.
    block_size:
        Tokens per page.  Defaults to ``short_plan["block_size"]``; when both are supplied they
        must agree.
    request_id, generation:
        Identity recorded on the reconstructed plan.  They are informational here; pass them on to
        :meth:`ReclaimPagingPlan.to_paging_plan` / ``assert_fresh`` when the plan crosses a
        scheduler epoch.
    seq_len:
        Filled logical positions.  Defaults to ``short_plan["seq_len"]`` or
        ``len(row) * block_size``.  It must not exceed the row capacity.
    source, metadata:
        Provenance recorded on the plan and its JSON view.

    Raises
    ------
    LegacyShortRowPlanError
        If the plan is not a block-table rewrite, its kept/dead sets do not partition the prompt
        pages, its short row disagrees with the supplied row, or the row is too short.
    """
    if not isinstance(short_plan, Mapping):
        raise LegacyShortRowPlanError(
            f"short_plan must be a mapping, got {type(short_plan).__name__}")
    mode = short_plan.get("mode")
    if mode is not None and str(mode) != "block_table_rewrite":
        raise LegacyShortRowPlanError(
            f"not a block-table rewrite plan (mode={mode!r})")

    plan_block_size = short_plan.get("block_size")
    if block_size is None:
        if plan_block_size is None:
            raise LegacyShortRowPlanError(
                "block_size is missing from both the plan and the call")
        block_size = int(plan_block_size)
    block_size = int(block_size)
    if block_size <= 0:
        raise LegacyShortRowPlanError(f"block_size must be positive, got {block_size}")
    if plan_block_size is not None and int(plan_block_size) != block_size:
        raise LegacyShortRowPlanError(
            f"block_size mismatch: plan says {plan_block_size}, call says {block_size}")

    row_snapshot = _normalise_row(row)
    n_pages = len(row_snapshot)
    if n_pages == 0:
        raise LegacyShortRowPlanError("row is empty")

    kept = _int_list(short_plan.get("kept_block_indices") or (), "kept_block_indices")
    dead = _int_list(short_plan.get("dead_block_indices") or (), "dead_block_indices")
    total = short_plan.get("num_blocks_total")
    if total is None:
        prompt_pages = len(kept) + len(dead)
    else:
        prompt_pages = int(total)
    if prompt_pages <= 0:
        raise LegacyShortRowPlanError(f"num_blocks_total must be positive, got {prompt_pages}")
    if prompt_pages > n_pages:
        raise LegacyShortRowPlanError(
            f"plan describes {prompt_pages} prompt pages but the row has {n_pages}")
    if any(page >= prompt_pages for page in kept + dead):
        raise LegacyShortRowPlanError(
            f"kept/dead page outside the {prompt_pages}-page prompt")
    _partition(kept, dead, prompt_pages, "short-row plan")

    if seq_len is None:
        seq_len = short_plan.get("seq_len")
    if seq_len is None:
        seq_len = prompt_pages * block_size
    seq_len = int(seq_len)
    if seq_len <= 0:
        raise LegacyShortRowPlanError(f"seq_len must be positive, got {seq_len}")
    if seq_len > n_pages * block_size:
        raise LegacyShortRowPlanError(
            f"seq_len {seq_len} exceeds row capacity {n_pages * block_size}")
    if total is not None:
        # The plan's prompt pages are [0, prompt_pages).  A seq_len outside that range would
        # either leave plan pages unaccounted for or describe positions the plan never saw.
        min_seq_len = (prompt_pages - 1) * block_size + 1
        max_seq_len = prompt_pages * block_size
        if not min_seq_len <= seq_len <= max_seq_len:
            raise LegacyShortRowPlanError(
                f"seq_len {seq_len} is inconsistent with the plan's {prompt_pages} prompt "
                f"pages (expected [{min_seq_len}, {max_seq_len}])")

    for page in kept:
        if row_snapshot[page] is None:
            raise LegacyShortRowPlanError(
                f"kept page {page} is already null in the row; the plan is stale")
    logical_to_physical: list[BlockId] = list(row_snapshot)
    for page in dead:
        if row_snapshot[page] is None:
            raise LegacyShortRowPlanError(
                f"dead page {page} is already null in the row; the plan is stale")
        logical_to_physical[page] = None

    # A real block-table row can be longer than the prompt (vLLM sizes it for max_model_len).
    # Pages past the prompt are generation capacity and are not nulled; they count as retained.
    retained_pages = tuple(page for page in range(n_pages)
                           if logical_to_physical[page] is not None)
    legacy_short_row = tuple(int(row_snapshot[page]) for page in kept)

    # Validate the recorded short row when the plan carries one.  The old planner returns kept
    # logical indices; a caller may have persisted the physical ids instead.  Accept exactly one
    # of the two forms and reject anything else (that is a plan/row mismatch, not a migration).
    recorded = short_plan.get("new_block_table_row")
    if recorded is not None:
        recorded_row = _int_list(recorded, "new_block_table_row")
        if recorded_row == kept:
            pass                                   # logical-index form (old planner)
        elif recorded_row == legacy_short_row:
            pass                                   # physical-id form (persisted short row)
        else:
            raise LegacyShortRowPlanError(
                "new_block_table_row does not match the row: expected kept logical indices "
                f"{list(kept)} or their physical ids {list(legacy_short_row)}, got "
                f"{list(recorded_row)}")

    freed = _freed_blocks(row_snapshot, logical_to_physical, dead)
    return ReclaimPagingPlan(
        request_id=str(request_id if request_id is not None
                       else short_plan.get("request_id") or "legacy"),
        generation=int(generation),
        block_size=block_size,
        row_snapshot=row_snapshot,
        logical_to_physical=tuple(logical_to_physical),
        kept_pages=retained_pages,
        dead_pages=dead,
        freed_block_ids=freed,
        legacy_short_row=legacy_short_row,
        seq_len=seq_len,
        prompt_pages=(seq_len + block_size - 1) // block_size,
        source=str(source),
        metadata=MappingProxyType(dict(metadata or {})),
    )


def from_short_row(short_row: Sequence[BlockId], row: Sequence[BlockId], block_size: int, *,
                   request_id: str | None = None, generation: int = 0,
                   seq_len: int | None = None,
                   source: str = "literal_short_row",
                   metadata: Mapping[str, Any] | None = None) -> ReclaimPagingPlan:
    """Reconstruct a same-length plan from a literal short row (e.g. ``[10, 13]``).

    Each short-row entry is matched to the **first unmatched** logical page of ``row`` with the same
    physical block id.  A duplicated block id is therefore ambiguous; the first occurrence wins,
    which matches the ascending-page order the old planner produced.  Prefer
    :func:`from_short_row_plan` when the plan's kept indices are available.
    """
    row_snapshot = _normalise_row(row)
    short = _int_list(short_row, "short_row")
    if len(short) > len(row_snapshot):
        raise LegacyShortRowPlanError(
            f"short row has {len(short)} entries but the row has {len(row_snapshot)}")
    used: set[int] = set()
    kept_pages: list[int] = []
    for value in short:
        match = next((page for page, block in enumerate(row_snapshot)
                      if page not in used and block is not None and int(block) == value), None)
        if match is None:
            raise LegacyShortRowPlanError(
                f"short-row block {value} does not match any unmatched page of the row")
        used.add(match)
        kept_pages.append(match)
    kept = tuple(sorted(kept_pages))
    prompt_pages = len(row_snapshot)
    dead = tuple(page for page in range(prompt_pages) if page not in used)
    if seq_len is None:
        seq_len = prompt_pages * int(block_size)
    logical_to_physical = [row_snapshot[page] if page in used else None
                           for page in range(prompt_pages)]
    return ReclaimPagingPlan(
        request_id=str(request_id if request_id is not None else "legacy"),
        generation=int(generation),
        block_size=int(block_size),
        row_snapshot=row_snapshot,
        logical_to_physical=tuple(logical_to_physical),
        kept_pages=kept,
        dead_pages=dead,
        freed_block_ids=_freed_blocks(row_snapshot, logical_to_physical, dead),
        legacy_short_row=tuple(short),
        seq_len=int(seq_len),
        prompt_pages=(int(seq_len) + int(block_size) - 1) // int(block_size),
        source=str(source),
        metadata=MappingProxyType(dict(metadata or {})),
    )


def migrate_scattered_reclaim(selection: Any, seq_len: int, recent: int, sinks: int,
                              block_size: int, *, row: Sequence[BlockId] | None = None,
                              request_id: str | None = None, generation: int = 0,
                              metadata: Mapping[str, Any] | None = None) -> ReclaimPagingPlan:
    """Run the old planner and convert its short-row output in one call.

    ``row`` must be the request's physical block-table row.  When omitted, the identity row
    ``range(num_blocks_total)`` is used, which is what the old planner's
    ``new_block_table_row`` implicitly assumes (kept logical index == physical block id).  Pass the
    real row whenever physical ids differ from logical page indices; otherwise the reconstructed
    row keeps the right *length* but the wrong *ids*.
    """
    legacy = plan_scattered_reclaim(selection, seq_len, recent, sinks, block_size)
    if row is None:
        row = list(range(int(legacy["num_blocks_total"])))
        source = "migrate_scattered_reclaim:identity_row"
    else:
        source = "migrate_scattered_reclaim:explicit_row"
    return from_short_row_plan(
        legacy, row, block_size=block_size, request_id=request_id, generation=generation,
        seq_len=seq_len, source=source, metadata=metadata)


def resolve_short_row_plan(short_plan: Mapping[str, Any], row: Sequence[BlockId], position: int,
                           *, block_size: int | None = None) -> tuple[int, int] | None:
    """Resolve one position through the reconstructed row (convenience for tests/audits)."""
    plan = from_short_row_plan(short_plan, row, block_size=block_size)
    return plan.resolve(position)


def apply_short_row_legacy(short_plan: Mapping[str, Any] | ReclaimPagingPlan, *,
                           stacklevel: int = 2) -> list[int]:
    """**Deprecated.**  Return the old short row, preserving its index shift.

    The function exists so a caller that has not migrated can keep the legacy behaviour while the
    deprecation is visible in logs and tests.  It emits :class:`DeprecationWarning` on every call.
    The returned list is the old ``new_block_table_row`` (kept logical page indices, or the
    physical ids when a :class:`ReclaimPagingPlan` is supplied); it is **not** a valid block table
    for a cache that resolves ``position // block_size``.  Use :func:`from_short_row_plan` and
    :meth:`ReclaimPagingPlan.resolve` instead.
    """
    warnings.warn(
        "apply_short_row_legacy() returns a SHORT block-table row; position // block_size shifts "
        "after the first dead page (canonical: row [10,11,12,13], keep {0,3}, position 13 -> "
        "IndexError). Migrate to from_short_row_plan()/PagingPlan.",
        DeprecationWarning, stacklevel=stacklevel)
    if isinstance(short_plan, ReclaimPagingPlan):
        return list(short_plan.legacy_short_row)
    recorded = short_plan.get("new_block_table_row")
    if recorded is None:
        raise LegacyShortRowPlanError("short plan has no new_block_table_row to return")
    return [int(value) for value in recorded]


def short_row_length_shift_demo() -> dict[str, Any]:
    """Reproduce the canonical example and show both rows side by side.

    Returns a JSON-friendly dict with the reconstructed row, the live/dead resolutions, and the
    failure the short row produces for position 13.
    """
    row = [10, 11, 12, 13]
    block_size = 4
    legacy = {
        "mode": "block_table_rewrite",
        "seq_len": 16,
        "block_size": block_size,
        "num_blocks_total": 4,
        "kept_block_indices": [0, 3],
        "dead_block_indices": [1, 2],
        "new_block_table_row": [0, 3],
    }
    plan = from_short_row_plan(legacy, row, block_size=block_size, request_id="demo",
                               generation=7)
    short_row = [row[page] for page in (0, 3)]
    short_error: str | None = None
    try:
        resolve(short_row, 13, block_size)
    except Exception as exc:                              # noqa: BLE001 - demonstration
        short_error = f"{type(exc).__name__}: {exc}"
    return {
        "row": row,
        "block_size": block_size,
        "kept_logical_pages": [0, 3],
        "old_short_row": short_row,
        "new_same_length_row": plan.same_length_row,
        "position_13_fixed": plan.resolve(13),
        "position_4_dead": plan.resolve(4),
        "position_13_short_row_error": short_error,
        "position_4_short_row_shifted": resolve(short_row, 4, block_size),
        "freed_block_ids": list(plan.freed_block_ids),
        "length_preserved": len(plan.same_length_row) == len(row),
    }
