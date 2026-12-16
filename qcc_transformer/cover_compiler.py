"""Multi-query coverage page selection (reference implementation, CPU only).

The shipped compile ranks *tokens* by attention and keeps the top slots.  That answers one query
well and can fail another: a page can carry little total attention mass yet hold the only evidence
that a rare question needs.  This module selects **physical pages** for a union of query probes:

* **probes** -- the current question, sentence/evidence-access queries, stratified prompt
  positions, optional generated-trajectory revisits, and optional pre-RoPE horizon queries for
  candidate future positions;
* **per-query-head scoring** -- every ``(probe, query head)`` is scored independently; query heads
  inside a GQA group are never averaged before the worst-case is taken (averaging lets a majority
  outvote a rare head);
* **exact page statistics** -- for each probe ``q`` and page ``p``, with full-attention
  probabilities ``a_i(q)`` over the causal prefix::

      m_p(q) = sum_{i in p} a_i(q)
      u_p(q) = sum_{i in p} a_i(q) v_i
      o_S(q) = sum_{p in S} u_p / sum_{p in S} m_p
      error  = ||o_S(q) - o_full(q)|| / max(RMS_V(q), epsilon)

  ``o_S`` is exact subset attention: it is the same output as re-softmaxing over the retained
  pages, because the page sums are additive.  The normaliser is the RMS value norm over the causal
  prefix, with an epsilon guard so an all-zero V cache reports ``0`` rather than ``nan``;
* **objective** -- minimise ``max_q error + 0.1 * mean_q error + lambda * (1 - min_q mass)``
  subject to the union of live pages fitting the byte budget, with mandatory pages (sinks,
  recent, evidence) always retained.  Greedy adds the page that most improves the worst response,
  then a single-page swap pass, with an optional pair-swap pass to test complementarity;
* **storage (``page_scope``)** -- ``"union"`` (default, backward compatible) selects one page set
  shared by every KV head, because the cache stores native KV heads; bytes count the union once,
  not once per query head.  ``"kv_head"`` selects pages **independently per KV head** under a
  per-head page budget derived from the same byte budget (a full page set is one page per KV
  head, so ``budget_pages`` is both the shared-set count and the per-head count); bytes are
  ``sum_h pages_h * page_bytes_per_head`` with
  ``page_bytes_per_head = 2 * block_size * D * item_bytes``.  The union of page ids across heads
  can exceed one shared page set, but the retained token slots per head -- and therefore the
  physical bytes -- are the same as the union scope at the same budget.

Selection and held-out validation probes are kept disjoint.  The module is deterministic given
``seed``, uses no GPU, and has no model/download dependency: callers pass pre-RoPE or post-RoPE
``q``/``k``/``v`` tensors for one layer.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import torch

__all__ = [
    "CoverPlan",
    "MandatoryOverflowError",
    "ObjectiveValue",
    "PageStats",
    "ProbeSet",
    "apply_rope",
    "attention_mass_select",
    "build_probes",
    "compile_cover",
    "normalized_errors",
    "normalized_errors_per_head",
    "objective_value",
    "page_statistics",
    "retained_mass",
    "retained_mass_per_head",
    "rope_cos_sin",
    "subset_output",
]

_TINY = 1e-300
_TOL = 1e-12


class MandatoryOverflowError(ValueError):
    """The mandatory page set alone exceeds the byte/page budget.

    A compiler that silently drops a sink/recent/evidence page (or silently exceeds the budget)
    would misreport both quality and memory; this is a hard error.
    """


# --------------------------------------------------------------------------- #
# probes
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ProbeSet:
    """Queries evaluated together, with their logical positions and provenance."""

    queries: torch.Tensor                  # [N, H, D]
    positions: tuple[int, ...]
    labels: tuple[str, ...]
    is_horizon: tuple[bool, ...]

    def __post_init__(self) -> None:
        if self.queries.ndim != 3:
            raise ValueError(f"probe queries must be [N,H,D], got {tuple(self.queries.shape)}")
        n = int(self.queries.shape[0])
        if not (len(self.positions) == len(self.labels) == len(self.is_horizon) == n):
            raise ValueError("probe metadata does not match the number of queries")

    @property
    def n_probes(self) -> int:
        return int(self.queries.shape[0])

    @property
    def n_heads(self) -> int:
        return int(self.queries.shape[1])

    @property
    def head_dim(self) -> int:
        return int(self.queries.shape[2])

    def positions_set(self) -> set[int]:
        return set(self.positions)


def _stratified(length: int, n: int, *, seed: int, exclude: set[int] | None = None) -> list[int]:
    """``n`` deterministic stratified positions in ``[0, length)``, skipping ``exclude``."""
    if n <= 0 or length <= 0:
        return []
    excluded = exclude or set()
    out: list[int] = []
    chosen: set[int] = set()
    for i in range(n):
        lo = (i * length) // n
        hi = ((i + 1) * length) // n
        width = hi - lo
        if width <= 0:
            continue
        generator = torch.Generator()
        generator.manual_seed((int(seed) * 1_000_003 + i * 97 + 17) & 0x7FFFFFFF)
        start = lo + int(torch.randint(0, width, (1,), generator=generator).item())
        for step in range(width):
            candidate = lo + ((start - lo + step) % width)
            if candidate in excluded or candidate in chosen:
                continue
            out.append(candidate)
            chosen.add(candidate)
            break
    return out


def _normalise_cos_sin(cos: torch.Tensor, sin: torch.Tensor,
                       n: int) -> tuple[torch.Tensor, torch.Tensor]:
    if cos.ndim == 3:
        cos = cos[:, 0, :]
    if sin.ndim == 3:
        sin = sin[:, 0, :]
    if cos.shape[0] != n or sin.shape[0] != n:
        raise ValueError(f"cos/sin rows {cos.shape[0]}/{sin.shape[0]} != {n} horizon probes")
    return cos, sin


def rope_cos_sin(positions: Sequence[int], head_dim: int, *, theta: float = 10000.0,
                 dtype: torch.dtype = torch.float64,
                 device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotary cos/sin tables for ``positions`` (half-split / HF convention)."""
    if head_dim % 2:
        raise ValueError(f"RoPE needs an even head_dim, got {head_dim}")
    pos = torch.as_tensor(list(positions), dtype=dtype, device=device)
    inv_freq = theta ** (-torch.arange(0, head_dim, 2, dtype=dtype, device=device) / head_dim)
    freqs = torch.outer(pos, inv_freq)                     # [N, D/2]
    emb = torch.cat([freqs, freqs], dim=-1)                # [N, D]
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding to ``[N, H, D]`` queries using ``[N, D]`` tables."""
    if cos.shape[-1] != x.shape[-1]:
        raise ValueError(f"RoPE table width {cos.shape[-1]} != head_dim {x.shape[-1]}")
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    return x * cos.unsqueeze(-2) + rotated * sin.unsqueeze(-2)


def build_probes(
    q: torch.Tensor,
    *,
    question_end: int | None = None,
    question_window: int = 8,
    sentence_positions: Sequence[int] = (),
    selection_indices: Sequence[int] = (),
    n_stratified: int = 8,
    revisit_positions: Sequence[int] = (),
    revisit_queries: torch.Tensor | None = None,
    include_horizon: bool = False,
    horizon_positions: Sequence[int] = (),
    horizon_queries: torch.Tensor | None = None,
    rotate_horizon: bool = False,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    validation_indices: Sequence[int] | None = None,
    n_validation: int = 4,
    seed: int = 0,
) -> tuple[ProbeSet, ProbeSet]:
    """Build disjoint selection and held-out validation probe sets from prompt queries.

    ``q`` is ``[L, H, D]``: one query row per prompt position for one layer.  Probe categories
    are unioned in this order (first occurrence of a position wins):

    1. the current question: the last ``question_window`` positions ending at ``question_end``
       (default ``L``); set ``question_window=0`` to disable;
    2. sentence-level evidence-access queries supplied by the caller as ``sentence_positions``
       (this CPU reference has no tokenizer, so semantic sentence derivation stays with the
       caller);
    3. explicit ``selection_indices``;
    4. ``n_stratified`` deterministic stratified positions across the prompt;
    5. optional generated-trajectory revisits (prompt positions reuse ``q``; future positions need
       ``revisit_queries``);
    6. optional horizon probes when ``include_horizon=True``.  A horizon query is *pre-RoPE* by
       default: the last prompt query is reused and **no rotation is applied**.  Set
       ``rotate_horizon=True`` to rotate it to the horizon position with supplied or default
       tables.  Future positions must be ``>= L``.

    Validation positions are either exactly ``validation_indices`` or ``n_validation`` stratified
    positions drawn from the complement of the selection positions.  A selection/validation
    overlap raises ``ValueError``: scoring a page on its own selection probe and calling it
    held-out would make the experiment meaningless.
    """
    if q.ndim != 3:
        raise ValueError(f"q must be [L,H,D], got {tuple(q.shape)}")
    length, n_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    if length == 0:
        raise ValueError("cannot build probes for an empty prompt")

    order: list[tuple[int, str, bool, torch.Tensor]] = []
    seen_prompt: set[int] = set()
    seen_any: set[int] = set()

    def add_prompt(position: int, label: str) -> None:
        if position in seen_prompt:
            return
        if position < 0 or position >= length:
            raise ValueError(f"prompt probe position {position} outside [0, {length})")
        seen_prompt.add(position)
        seen_any.add(position)
        order.append((position, label, False, q[position]))

    if question_window > 0:
        end = length if question_end is None else int(question_end)
        end = min(max(end, 0), length)
        for position in range(max(0, end - int(question_window)), end):
            add_prompt(position, f"question:{position}")

    for position in sentence_positions:
        add_prompt(int(position), f"sentence:{int(position)}")
    for position in selection_indices:
        add_prompt(int(position), f"explicit:{int(position)}")

    reserved = set(int(p) for p in (validation_indices or ()))
    if reserved:
        for position in reserved:
            if position < 0 or position >= length:
                raise ValueError(f"validation position {position} outside [0, {length})")
        overlap = reserved & seen_prompt
        if overlap:
            raise ValueError(
                f"selection and validation probes overlap at {sorted(overlap)}; they must be "
                "disjoint")

    stratified = _stratified(length, int(n_stratified), seed=seed)
    for position in stratified:
        if position in reserved:
            continue
        add_prompt(position, f"stratified:{position}")

    revisit = [int(p) for p in revisit_positions]
    revisit_tensor = None
    if revisit:
        if revisit_queries is not None:
            revisit_tensor = revisit_queries
            if revisit_tensor.ndim != 3 or revisit_tensor.shape[0] != len(revisit):
                raise ValueError("revisit_queries must be [len(revisit_positions), H, D]")
        for i, position in enumerate(revisit):
            if position in seen_any:
                continue
            if position < 0:
                raise ValueError(f"revisit position {position} is negative")
            if position < length:
                add_prompt(position, f"revisit:{position}")
            else:
                if revisit_tensor is None:
                    raise ValueError(
                        f"future revisit position {position} needs revisit_queries")
                seen_any.add(position)
                order.append((position, f"revisit:{position}", False, revisit_tensor[i]))

    if include_horizon and horizon_positions:
        horizon = [int(p) for p in horizon_positions]
        for position in horizon:
            if position < length:
                raise ValueError(
                    f"horizon position {position} is not in the future (prompt length {length})")
        if horizon_queries is not None:
            base = horizon_queries
            if base.ndim != 3 or base.shape[0] != len(horizon):
                raise ValueError("horizon_queries must be [len(horizon_positions), H, D]")
        else:
            base = q[-1].unsqueeze(0).repeat(len(horizon), 1, 1)
        if base.shape[1:] != (n_heads, head_dim):
            raise ValueError(
                f"horizon queries must be [N,{n_heads},{head_dim}], got {tuple(base.shape)}")
        if rotate_horizon:
            if cos is None or sin is None:
                cos, sin = rope_cos_sin(horizon, head_dim, dtype=q.dtype, device=q.device)
            cos_n, sin_n = _normalise_cos_sin(cos, sin, len(horizon))
            rotated = apply_rope(base, cos_n.to(base.dtype), sin_n.to(base.dtype))
        else:
            rotated = base
        for i, position in enumerate(horizon):
            if position in seen_any:
                continue
            seen_any.add(position)
            order.append((position, f"horizon:{position}", True, rotated[i]))

    if not order:
        raise ValueError(
            "no selection probes: enable the question window, request stratified probes, or pass "
            "selection_indices")

    selection = ProbeSet(
        queries=torch.stack([entry[3] for entry in order], dim=0),
        positions=tuple(entry[0] for entry in order),
        labels=tuple(entry[1] for entry in order),
        is_horizon=tuple(entry[2] for entry in order),
    )

    if validation_indices is not None:
        validation_positions = [int(p) for p in validation_indices]
        overlap = set(validation_positions) & selection.positions_set()
        if overlap:
            raise ValueError(
                f"selection and validation probes overlap at {sorted(overlap)}; they must be "
                "disjoint")
        if any(p < 0 or p >= length for p in validation_positions):
            raise ValueError("validation positions must be inside the prompt")
    else:
        validation_positions = _stratified(
            length, int(n_validation), seed=int(seed) + 7919,
            exclude=selection.positions_set())

    validation = ProbeSet(
        queries=(q[torch.tensor(validation_positions, dtype=torch.long, device=q.device)]
                 if validation_positions else q.new_zeros((0, n_heads, head_dim))),
        positions=tuple(validation_positions),
        labels=tuple(f"validation:{p}" for p in validation_positions),
        is_horizon=tuple(False for _ in validation_positions),
    )
    return selection, validation


# --------------------------------------------------------------------------- #
# exact page statistics
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PageStats:
    """Per-probe, per-query-head page sums and the full-attention reference output.

    ``mass`` is ``m_p(q)`` -- the attention probability a page receives.  ``contribution`` is
    ``u_p(q)`` -- the attention-weighted value sum.  ``full_output`` is the exact full-attention
    output and ``rms_v`` the RMS value norm over the causal prefix used to normalise errors.
    """

    mass: torch.Tensor                     # [N, H, P]
    contribution: torch.Tensor             # [N, H, P, D]
    full_output: torch.Tensor              # [N, H, D]
    rms_v: torch.Tensor                    # [N, H]
    positions: tuple[int, ...]
    block_size: int
    length: int
    scale: float
    n_kv_heads: int = 1

    @property
    def n_probes(self) -> int:
        return int(self.mass.shape[0])

    @property
    def n_heads(self) -> int:
        return int(self.mass.shape[1])

    @property
    def n_pages(self) -> int:
        return int(self.mass.shape[2])

    @property
    def head_dim(self) -> int:
        return int(self.contribution.shape[3])

    def subset_output(self, pages: Iterable[int]) -> torch.Tensor:
        return subset_output(self, pages)

    def retained_mass(self, pages: Iterable[int]) -> torch.Tensor:
        return retained_mass(self, pages)

    def errors(self, pages: Iterable[int],
               epsilon_rms: float = 1e-12) -> torch.Tensor:
        return normalized_errors(self, pages, epsilon_rms=epsilon_rms)


def _page_indices(block_size: int, length: int) -> torch.Tensor:
    return torch.arange(length, dtype=torch.long) // int(block_size)


def page_statistics(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    block_size: int,
    positions: Sequence[int] | None = None,
    scale: float | None = None,
    dtype: torch.dtype = torch.float64,
    probe_chunk: int = 8,
) -> PageStats:
    """Exact causal full-attention page sums for a batch of probe queries.

    ``q`` is ``[N, H, D]`` query rows (probes), ``k``/``v`` are ``[L, G, D]`` with ``H % G == 0``
    and GQA mapping ``head h -> kv head h // (H // G)``.  ``positions[n]`` is the logical position
    of probe ``n``; keys at indices ``<= position`` are visible (a position ``>= L`` sees the
    whole prompt).  When ``positions`` is omitted the probes are assumed to be the prompt itself
    and ``q`` must have ``L`` rows.  Computations run in ``dtype`` (float64 by default) for a
    reproducible reference.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("q must be [N,H,D] and k/v must be [L,G,D]")
    length = int(k.shape[0])
    if v.shape != k.shape:
        raise ValueError(f"k/v shapes differ: {tuple(k.shape)} vs {tuple(v.shape)}")
    n_probes, n_heads, head_dim = (int(x) for x in q.shape)
    n_kv_heads = int(k.shape[1])
    if n_heads % n_kv_heads:
        raise ValueError(
            f"n_heads {n_heads} must be a multiple of n_kv_heads {n_kv_heads}")
    if int(k.shape[2]) != head_dim:
        raise ValueError(f"head_dim mismatch: q {head_dim}, k {int(k.shape[2])}")
    if length == 0:
        raise ValueError("k/v must have at least one position")

    if positions is None:
        if n_probes != length:
            raise ValueError(
                "positions are required when the number of probes differs from the prompt "
                f"length ({n_probes} != {length})")
        positions_tuple = tuple(range(length))
    else:
        positions_tuple = tuple(int(p) for p in positions)
        if len(positions_tuple) != n_probes:
            raise ValueError(
                f"got {len(positions_tuple)} positions for {n_probes} probes")
        if any(p < 0 for p in positions_tuple):
            raise ValueError("probe positions must be non-negative")

    scale = float(head_dim ** -0.5 if scale is None else scale)
    q = q.to(dtype=dtype)
    k = k.to(dtype=dtype)
    v = v.to(dtype=dtype)

    repeat = n_heads // n_kv_heads
    kv_index = torch.arange(n_heads, device=k.device) // repeat
    k_exp = k.index_select(1, kv_index)                     # [L, H, D]
    v_exp = v.index_select(1, kv_index)                     # [L, H, D]

    scores = torch.einsum("nhd,lhd->nhl", q, k_exp) * scale  # [N, H, L]
    pos_tensor = torch.tensor(positions_tuple, dtype=torch.long, device=k.device)
    limits = pos_tensor.clamp(min=0, max=length - 1)
    key_index = torch.arange(length, device=k.device).unsqueeze(0)   # [1, L]
    visible = key_index <= limits.unsqueeze(1)                       # [N, L]
    scores = scores.masked_fill(~visible.unsqueeze(1), float("-inf"))
    alpha = torch.softmax(scores, dim=-1)                            # [N, H, L]

    n_pages = (length + block_size - 1) // block_size
    pad = n_pages * block_size - length
    import torch.nn.functional as _F

    # Page-level reduction without ever materialising [N, H, L, D].  The old formulation
    # (alpha.unsqueeze(-1) * v_exp) allocates N*H*L*D elements: at 3B geometry, 32K context
    # and a handful of probes that is >10 GiB in float64 and OOMs.  Chunking probes and
    # reducing one page-block at a time keeps peak memory at O(H * L + H * page * D).
    v_padded = (_F.pad(v_exp, (0, 0, 0, 0, 0, pad)) if pad else v_exp)  # [L(+pad), H, D]
    v_blocks = v_padded.reshape(n_pages, block_size, n_heads, head_dim)

    probe_chunk = max(1, int(probe_chunk))
    mass_chunks, contribution_chunks, full_chunks = [], [], []
    for start in range(0, n_probes, probe_chunk):
        stop = min(start + probe_chunk, n_probes)
        a = alpha[start:stop]                                       # [n, H, L]
        a_blocks = (_F.pad(a, (0, pad)) if pad else a)
        a_blocks = a_blocks.reshape(stop - start, n_heads, n_pages, block_size)
        mass_chunks.append(a_blocks.sum(dim=-1))                    # [n, H, P]
        contribution_chunks.append(torch.einsum("nhpb,pbhd->nhpd", a_blocks, v_blocks))
        full_chunks.append(torch.einsum("nhl,lhd->nhd", a, v_exp))
    mass = torch.cat(mass_chunks, dim=0)
    contribution = torch.cat(contribution_chunks, dim=0)
    full_output = torch.cat(full_chunks, dim=0)

    square_norm = (v_exp * v_exp).sum(dim=-1)                        # [L, H]
    cumulative = square_norm.cumsum(dim=0)                           # [L, H]
    counts = (pos_tensor + 1).clamp(min=1, max=length).to(dtype)     # [N]
    at = cumulative.index_select(0, limits)                          # [N, H]
    rms_v = torch.sqrt(at / counts.unsqueeze(1))

    return PageStats(
        mass=mass,
        contribution=contribution,
        full_output=full_output,
        rms_v=rms_v,
        positions=positions_tuple,
        block_size=int(block_size),
        length=length,
        scale=scale,
        n_kv_heads=n_kv_heads,
    )


def _selected_pages(stats: PageStats, pages: Iterable[int]) -> torch.Tensor:
    values = sorted({int(p) for p in pages})
    if any(p < 0 or p >= stats.n_pages for p in values):
        raise ValueError(f"page index outside [0, {stats.n_pages}): {values}")
    return torch.tensor(values, dtype=torch.long, device=stats.mass.device)


def subset_output(stats: PageStats, pages: Iterable[int]) -> torch.Tensor:
    """Exact subset attention output ``sum_{p in S} u_p / sum_{p in S} m_p``.

    An empty page set yields zeros (and zero retained mass): there is no attention left to
    normalise, so the caller sees the uncompensated reference error rather than ``nan``.
    """
    index = _selected_pages(stats, pages)
    if index.numel() == 0:
        return torch.zeros_like(stats.full_output)
    numerator = stats.contribution.index_select(2, index).sum(dim=2)
    denominator = stats.mass.index_select(2, index).sum(dim=2)
    output = numerator / denominator.clamp_min(_TINY).unsqueeze(-1)
    return torch.where(denominator.unsqueeze(-1) > _TINY, output,
                       torch.zeros_like(output))


def retained_mass(stats: PageStats, pages: Iterable[int]) -> torch.Tensor:
    """Total attention probability over ``pages`` for every probe and query head."""
    index = _selected_pages(stats, pages)
    if index.numel() == 0:
        return torch.zeros_like(stats.rms_v)
    return stats.mass.index_select(2, index).sum(dim=2)


def normalized_errors(stats: PageStats, pages: Iterable[int],
                      epsilon_rms: float = 1e-12) -> torch.Tensor:
    """``||o_S(q) - o_full(q)|| / max(RMS_V(q), epsilon)`` per probe **and query head**.

    The output has shape ``[N, H]``.  It is deliberately not reduced over heads: reducing first
    is how a GQA group's majority would outvote a rare head.
    """
    if epsilon_rms <= 0:
        raise ValueError(f"epsilon_rms must be positive, got {epsilon_rms}")
    output = subset_output(stats, pages)
    difference = (output - stats.full_output).norm(dim=-1)
    return difference / stats.rms_v.clamp_min(float(epsilon_rms))


# --------------------------------------------------------------------------- #
# objective and baselines
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ObjectiveValue:
    """The multi-query cover objective and its components."""

    worst: float
    mean: float
    min_retained_mass: float
    coverage_penalty: float
    total: float

    def as_dict(self) -> dict[str, float]:
        return {
            "worst": self.worst,
            "mean": self.mean,
            "min_retained_mass": self.min_retained_mass,
            "coverage_penalty": self.coverage_penalty,
            "total": self.total,
        }


def objective_value(errors: torch.Tensor, mass: torch.Tensor,
                    *, lambda_retained: float = 0.1) -> ObjectiveValue:
    """Evaluate ``max + 0.1*mean + lambda*(1-min_mass)`` over all probe-head pairs."""
    if errors.numel() == 0:
        return ObjectiveValue(0.0, 0.0, 0.0, float(lambda_retained), float(lambda_retained))
    worst = float(errors.max().item())
    mean = float(errors.mean().item())
    min_mass = float(mass.min().item())
    penalty = float(lambda_retained) * max(0.0, 1.0 - min_mass)
    return ObjectiveValue(worst=worst, mean=mean, min_retained_mass=min_mass,
                          coverage_penalty=penalty, total=worst + 0.1 * mean + penalty)


def _errors_from_sums(stats: PageStats, mass_sum: torch.Tensor,
                      contribution_sum: torch.Tensor, *,
                      epsilon_rms: float) -> torch.Tensor:
    """Per-probe/per-head errors from additive page sums (exact subset attention)."""
    output = contribution_sum / mass_sum.clamp_min(_TINY).unsqueeze(-1)
    output = torch.where(mass_sum.unsqueeze(-1) > _TINY, output,
                         torch.zeros_like(output))
    return ((output - stats.full_output).norm(dim=-1)
            / stats.rms_v.clamp_min(float(epsilon_rms)))


def _objective_from_sums(stats: PageStats, mass_sum: torch.Tensor,
                         contribution_sum: torch.Tensor, *,
                         epsilon_rms: float,
                         lambda_retained: float) -> ObjectiveValue:
    errors = _errors_from_sums(stats, mass_sum, contribution_sum,
                               epsilon_rms=epsilon_rms)
    return objective_value(errors, mass_sum, lambda_retained=lambda_retained)


def _kv_head_bounds(n_heads: int, n_kv_heads: int) -> list[tuple[int, int]]:
    """``[(lo, hi)]`` query-head ranges for each native KV head (GQA contiguity)."""
    if n_kv_heads <= 0 or n_heads % n_kv_heads:
        raise ValueError(f"{n_heads} query heads do not split into {n_kv_heads} KV heads")
    repeat = n_heads // n_kv_heads
    return [(index * repeat, (index + 1) * repeat) for index in range(n_kv_heads)]


def _head_page_stats(stats: PageStats, bounds: tuple[int, int]) -> PageStats:
    """The one-group view of ``stats`` used by the per-KV-head greedy objective."""
    lo, hi = bounds
    return PageStats(
        mass=stats.mass[:, lo:hi],
        contribution=stats.contribution[:, lo:hi],
        full_output=stats.full_output[:, lo:hi],
        rms_v=stats.rms_v[:, lo:hi],
        positions=stats.positions,
        block_size=stats.block_size,
        length=stats.length,
        scale=stats.scale,
        n_kv_heads=1,
    )


def _normalise_page_sets(stats: PageStats,
                         pages_per_head: Iterable[Iterable[int]]
                         ) -> tuple[tuple[int, ...], ...]:
    page_sets = tuple(tuple(sorted({int(p) for p in pages}))
                      for pages in pages_per_head)
    if len(page_sets) != int(stats.n_kv_heads):
        raise ValueError(
            f"got {len(page_sets)} per-KV-head page sets for {stats.n_kv_heads} KV heads")
    return page_sets


def _sums_per_head(stats: PageStats, pages_per_head: Iterable[Iterable[int]]
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """Additive page sums when query head ``h`` only sees its KV head's page set.

    ``n_heads == n_kv_heads`` (one query head per KV head) reduces exactly to
    :func:`subset_output`; with GQA the group's heads share the group's pages, which is what a
    cache that stores native KV heads can physically do.
    """
    page_sets = _normalise_page_sets(stats, pages_per_head)
    mass = torch.zeros((stats.n_probes, stats.n_heads), dtype=stats.mass.dtype,
                       device=stats.mass.device)
    contribution = torch.zeros((stats.n_probes, stats.n_heads, stats.head_dim),
                               dtype=stats.contribution.dtype,
                               device=stats.contribution.device)
    for pages, (lo, hi) in zip(page_sets, _kv_head_bounds(stats.n_heads, stats.n_kv_heads)):
        index = _selected_pages(stats, pages)
        if index.numel() == 0:
            continue
        mass[:, lo:hi] = stats.mass[:, lo:hi].index_select(2, index).sum(dim=2)
        contribution[:, lo:hi] = (stats.contribution[:, lo:hi]
                                  .index_select(2, index).sum(dim=2))
    return mass, contribution


def normalized_errors_per_head(stats: PageStats, pages_per_head: Iterable[Iterable[int]],
                               epsilon_rms: float = 1e-12) -> torch.Tensor:
    """``||o_S(q) - o_full(q)|| / max(RMS_V(q), eps)`` with per-KV-head page sets.

    Shape ``[N, H]``: each query head is scored only against the pages its native KV head
    keeps.  This is the evaluation counterpart of the ``page_scope="kv_head"`` compiler mode.
    """
    if epsilon_rms <= 0:
        raise ValueError(f"epsilon_rms must be positive, got {epsilon_rms}")
    mass, contribution = _sums_per_head(stats, pages_per_head)
    return _errors_from_sums(stats, mass, contribution, epsilon_rms=float(epsilon_rms))


def retained_mass_per_head(stats: PageStats,
                           pages_per_head: Iterable[Iterable[int]]) -> torch.Tensor:
    """Total attention probability over each KV head's own page set (shape ``[N, H]``)."""
    mass, _ = _sums_per_head(stats, pages_per_head)
    return mass


def attention_mass_select(
    stats: PageStats,
    *,
    budget_pages: int,
    mandatory_pages: Iterable[int] = (),
) -> tuple[int, ...]:
    """The baseline: top pages by summed attention mass over the selection probes.

    The baseline is defined on the aggregate attention mass (the shipped ranking).  Ties break by
    page id so the baseline is deterministic.
    """
    if budget_pages < 0:
        raise ValueError("budget_pages must be non-negative")
    mandatory = sorted({int(p) for p in mandatory_pages})
    if len(mandatory) > budget_pages:
        raise MandatoryOverflowError(
            f"{len(mandatory)} mandatory pages exceed the {budget_pages}-page budget")
    scores = stats.mass.sum(dim=(0, 1))
    ranked = sorted(range(stats.n_pages), key=lambda p: (-float(scores[p].item()), p))
    selected = list(mandatory)
    for page in ranked:
        if len(selected) >= budget_pages:
            break
        if page not in selected:
            selected.append(page)
    return tuple(sorted(selected))


# --------------------------------------------------------------------------- #
# selection
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class _SelectionOutcome:
    selected: tuple[int, ...]
    objective: ObjectiveValue
    greedy_adds: tuple[int, ...]
    swaps: tuple[tuple[int, int], ...]
    pair_swaps: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    pair_swaps_considered: int


def _sums_for_pages(stats: PageStats, pages: Iterable[int]
                    ) -> tuple[torch.Tensor, torch.Tensor]:
    index = _selected_pages(stats, pages)
    if index.numel() == 0:
        mass = torch.zeros((stats.n_probes, stats.n_heads), dtype=stats.mass.dtype,
                           device=stats.mass.device)
        contribution = torch.zeros((stats.n_probes, stats.n_heads, stats.head_dim),
                                   dtype=stats.contribution.dtype,
                                   device=stats.contribution.device)
        return mass, contribution
    mass = stats.mass.index_select(2, index).sum(dim=2)
    contribution = stats.contribution.index_select(2, index).sum(dim=2)
    return mass, contribution


def _greedy_cover(
    stats: PageStats,
    *,
    budget_pages: int,
    mandatory_pages: Sequence[int],
    lambda_retained: float,
    epsilon_rms: float,
    swap: bool,
    pair_swap: bool,
    swap_passes: int | None = None,
) -> _SelectionOutcome:
    selected = set(int(p) for p in mandatory_pages)
    mass_sum, contribution_sum = _sums_for_pages(stats, selected)
    current = _objective_from_sums(stats, mass_sum, contribution_sum,
                                   epsilon_rms=epsilon_rms,
                                   lambda_retained=lambda_retained)
    greedy_adds: list[int] = []

    lambda_retained = float(lambda_retained)
    full = stats.full_output                                  # [N, H, D]
    rms = stats.rms_v.clamp_min(float(epsilon_rms))           # [N, H]
    page_mass = stats.mass                                    # [N, H, P]
    page_contrib = stats.contribution                         # [N, H, P, D]

    def _totals(mass_sum: torch.Tensor, contribution_sum: torch.Tensor) -> torch.Tensor:
        """Vectorised objective for adding each page: shape [P]."""
        cand_mass = mass_sum.unsqueeze(-1) + page_mass                # [N,H,P]
        cand_contrib = contribution_sum.unsqueeze(-2) + page_contrib  # [N,H,P,D]
        safe = cand_mass.clamp_min(_TINY)
        out = cand_contrib / safe.unsqueeze(-1)
        out = torch.where(cand_mass.unsqueeze(-1) > _TINY, out, torch.zeros_like(out))
        err = (out - full.unsqueeze(2)).norm(dim=-1) / rms.unsqueeze(-1)  # [N,H,P]
        worst = err.amax(dim=(0, 1))
        mean = err.mean(dim=(0, 1))
        min_mass = cand_mass.amin(dim=(0, 1))
        return worst + 0.1 * mean + lambda_retained * (1.0 - min_mass).clamp_min(0.0)

    def _masked_argmin(values: torch.Tensor, forbidden: Iterable[int]) -> int:
        work = values.clone()
        blocked = [int(p) for p in forbidden]
        if blocked:
            idx = torch.tensor(blocked, dtype=torch.long, device=work.device)
            work[idx] = float("inf")
        return int(torch.argmin(work).item())

    while len(selected) < budget_pages:
        totals = _totals(mass_sum, contribution_sum)
        page = _masked_argmin(totals, selected)
        # Fill the budget even when one page alone cannot lower the worst case (a canonical
        # rare-query case needs two complementary pages); stop only at a zero-mass page.
        if float(page_mass[:, :, page].sum().item()) <= _TOL:
            break
        selected.add(page)
        greedy_adds.append(page)
        mass_sum = mass_sum + page_mass[:, :, page]
        contribution_sum = contribution_sum + page_contrib[:, :, page]
    current = _objective_from_sums(stats, mass_sum, contribution_sum,
                                   epsilon_rms=epsilon_rms,
                                   lambda_retained=lambda_retained)

    swaps: list[tuple[int, int]] = []
    if swap:
        mandatory_set = set(int(p) for p in mandatory_pages)
        pass_cap = 16 if swap_passes is None else max(1, int(swap_passes))
        max_passes = max(1, min(pass_cap, len(selected) + 2))
        for _ in range(max_passes):
            best_swap: tuple[float, int, int] | None = None
            for removed in sorted(selected):
                if removed in mandatory_set:
                    continue
                base_mass = mass_sum - page_mass[:, :, removed]
                base_contrib = contribution_sum - page_contrib[:, :, removed]
                totals = _totals(base_mass, base_contrib)
                added = _masked_argmin(totals, selected)
                value = float(totals[added].item())
                key = (value, removed, added)
                if value < current.total - _TOL and (best_swap is None or key < best_swap):
                    best_swap = key
            if best_swap is None:
                break
            _, removed, added = best_swap
            selected.remove(removed)
            selected.add(added)
            mass_sum = mass_sum - page_mass[:, :, removed] + page_mass[:, :, added]
            contribution_sum = (contribution_sum - page_contrib[:, :, removed]
                                + page_contrib[:, :, added])
            current = _objective_from_sums(stats, mass_sum, contribution_sum,
                                           epsilon_rms=epsilon_rms,
                                           lambda_retained=lambda_retained)
            swaps.append((removed, added))

    pair_swaps: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    pairs_considered = 0
    if pair_swap:
        mandatory_set = set(int(p) for p in mandatory_pages)
        for _ in range(4):
            removable = sorted(selected - mandatory_set)
            available = [p for p in range(stats.n_pages) if p not in selected]
            if len(removable) < 2 or len(available) < 2:
                break
            n_pair_combos = (len(removable) * (len(removable) - 1) // 2
                             * len(available) * (len(available) - 1) // 2)
            if n_pair_combos > 20_000:
                # Keep the experiment bounded: a deterministic prefix of each candidate list.
                removable = removable[:6]
                available = available[:16]
            best_pair: tuple[float, tuple[int, int], tuple[int, int]] | None = None
            for i in range(len(removable)):
                for j in range(i + 1, len(removable)):
                    r1, r2 = removable[i], removable[j]
                    base_mass = (mass_sum - stats.mass[:, :, r1] - stats.mass[:, :, r2])
                    base_contribution = (contribution_sum - stats.contribution[:, :, r1]
                                         - stats.contribution[:, :, r2])
                    for a in range(len(available)):
                        for b in range(a + 1, len(available)):
                            u1, u2 = available[a], available[b]
                            pairs_considered += 1
                            candidate_mass = (base_mass + stats.mass[:, :, u1]
                                              + stats.mass[:, :, u2])
                            candidate_contribution = (
                                base_contribution + stats.contribution[:, :, u1]
                                + stats.contribution[:, :, u2])
                            value = _objective_from_sums(
                                stats, candidate_mass, candidate_contribution,
                                epsilon_rms=epsilon_rms,
                                lambda_retained=lambda_retained)
                            key = (value.total, (r1, r2), (u1, u2))
                            if value.total < current.total - _TOL and (
                                    best_pair is None or key < best_pair):
                                best_pair = key
            if best_pair is None:
                break
            _, removed_pair, added_pair = best_pair
            for page in removed_pair:
                selected.remove(page)
            selected.update(added_pair)
            mass_sum = (mass_sum - stats.mass[:, :, removed_pair[0]]
                        - stats.mass[:, :, removed_pair[1]]
                        + stats.mass[:, :, added_pair[0]] + stats.mass[:, :, added_pair[1]])
            contribution_sum = (
                contribution_sum - stats.contribution[:, :, removed_pair[0]]
                - stats.contribution[:, :, removed_pair[1]]
                + stats.contribution[:, :, added_pair[0]]
                + stats.contribution[:, :, added_pair[1]])
            current = _objective_from_sums(stats, mass_sum, contribution_sum,
                                           epsilon_rms=epsilon_rms,
                                           lambda_retained=lambda_retained)
            pair_swaps.append((tuple(removed_pair), tuple(added_pair)))

    return _SelectionOutcome(
        selected=tuple(sorted(selected)),
        objective=current,
        greedy_adds=tuple(greedy_adds),
        swaps=tuple(swaps),
        pair_swaps=tuple(pair_swaps),
        pair_swaps_considered=pairs_considered,
    )


# --------------------------------------------------------------------------- #
# public plan
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class CoverPlan:
    """Selected pages, their original token positions, bytes, and per-probe errors."""

    selected_pages: tuple[int, ...]
    mandatory_pages: tuple[int, ...]
    original_positions: tuple[int, ...]
    union_bytes: int
    page_bytes: int
    budget_bytes: int
    budget_pages: int
    block_size: int
    length: int
    n_pages: int
    n_heads: int
    n_kv_heads: int
    seed: int
    lambda_retained: float
    selection_probe_positions: tuple[int, ...]
    selection_probe_labels: tuple[str, ...]
    validation_probe_positions: tuple[int, ...]
    validation_probe_labels: tuple[str, ...]
    selection_errors: tuple[float, ...]      # flattened probe-major, head-minor
    selection_per_probe_worst: tuple[float, ...]
    selection_worst_error: float
    selection_mean_error: float
    selection_objective: ObjectiveValue
    min_retained_mass: float
    validation_errors: tuple[float, ...]
    validation_per_probe_worst: tuple[float, ...]
    validation_worst_error: float
    validation_mean_error: float
    mass_baseline_pages: tuple[int, ...]
    mass_baseline_selection_errors: tuple[float, ...]
    mass_baseline_selection_worst_error: float
    mass_baseline_validation_errors: tuple[float, ...]
    mass_baseline_validation_worst_error: float
    greedy_adds: tuple[int, ...]
    swaps: tuple[tuple[int, int], ...]
    pair_swaps: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    pair_swaps_considered: int
    pair_swap_enabled: bool
    page_scope: str = "union"
    page_bytes_per_head: int = 0
    budget_pages_per_head: int = 0
    selected_pages_per_head: tuple[tuple[int, ...], ...] = ()
    page_counts_per_head: tuple[int, ...] = ()
    original_positions_per_head: tuple[tuple[int, ...], ...] = ()
    slots_per_head: tuple[int, ...] = ()
    slots_total: int = 0
    union_pages: int = 0
    union_page_set_bytes: int = 0
    total_page_pairs: int = 0
    mass_baseline_pages_per_head: tuple[tuple[int, ...], ...] = ()

    def selection_error_matrix(self) -> tuple[tuple[float, ...], ...]:
        """``[n_probes][n_heads]`` selection errors, preserving per-head independence."""
        return _unflatten(self.selection_errors, len(self.selection_probe_positions),
                          self.n_heads)

    def validation_error_matrix(self) -> tuple[tuple[float, ...], ...]:
        return _unflatten(self.validation_errors, len(self.validation_probe_positions),
                          self.n_heads)

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly summary for experiment artifacts."""
        return {
            "selected_pages": list(self.selected_pages),
            "mandatory_pages": list(self.mandatory_pages),
            "original_positions": list(self.original_positions),
            "union_bytes": self.union_bytes,
            "page_bytes": self.page_bytes,
            "budget_bytes": self.budget_bytes,
            "budget_pages": self.budget_pages,
            "block_size": self.block_size,
            "length": self.length,
            "n_pages": self.n_pages,
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "seed": self.seed,
            "lambda_retained": self.lambda_retained,
            "selection_probe_positions": list(self.selection_probe_positions),
            "selection_probe_labels": list(self.selection_probe_labels),
            "validation_probe_positions": list(self.validation_probe_positions),
            "validation_probe_labels": list(self.validation_probe_labels),
            "selection_errors": list(self.selection_errors),
            "selection_per_probe_worst": list(self.selection_per_probe_worst),
            "selection_worst_error": self.selection_worst_error,
            "selection_mean_error": self.selection_mean_error,
            "selection_objective": self.selection_objective.as_dict(),
            "min_retained_mass": self.min_retained_mass,
            "validation_errors": list(self.validation_errors),
            "validation_per_probe_worst": list(self.validation_per_probe_worst),
            "validation_worst_error": self.validation_worst_error,
            "validation_mean_error": self.validation_mean_error,
            "mass_baseline_pages": list(self.mass_baseline_pages),
            "mass_baseline_selection_errors": list(self.mass_baseline_selection_errors),
            "mass_baseline_selection_worst_error":
                self.mass_baseline_selection_worst_error,
            "mass_baseline_validation_errors": list(self.mass_baseline_validation_errors),
            "mass_baseline_validation_worst_error":
                self.mass_baseline_validation_worst_error,
            "greedy_adds": list(self.greedy_adds),
            "swaps": [list(pair) for pair in self.swaps],
            "pair_swaps": [[list(removed), list(added)]
                           for removed, added in self.pair_swaps],
            "pair_swaps_considered": self.pair_swaps_considered,
            "pair_swap_enabled": self.pair_swap_enabled,
            "page_scope": self.page_scope,
            "page_bytes_per_head": self.page_bytes_per_head,
            "budget_pages_per_head": self.budget_pages_per_head,
            "selected_pages_per_head": [list(pages)
                                        for pages in self.selected_pages_per_head],
            "page_counts_per_head": list(self.page_counts_per_head),
            "original_positions_per_head": [list(positions)
                                            for positions in
                                            self.original_positions_per_head],
            "slots_per_head": list(self.slots_per_head),
            "slots_total": self.slots_total,
            "union_pages": self.union_pages,
            "union_page_set_bytes": self.union_page_set_bytes,
            "total_page_pairs": self.total_page_pairs,
            "mass_baseline_pages_per_head": [list(pages) for pages in
                                             self.mass_baseline_pages_per_head],
        }


def _unflatten(values: Sequence[float], n_probes: int,
               n_heads: int) -> tuple[tuple[float, ...], ...]:
    if n_probes == 0:
        return ()
    return tuple(tuple(values[i * n_heads:(i + 1) * n_heads])
                 for i in range(n_probes))


def _page_token_positions(pages: Iterable[int], block_size: int,
                          length: int) -> tuple[int, ...]:
    out: list[int] = []
    for page in sorted({int(p) for p in pages}):
        start = page * block_size
        end = min(start + block_size, length)
        out.extend(range(start, end))
    return tuple(out)


def compile_cover(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    block_size: int,
    budget_pages: int | None = None,
    budget_bytes: int | None = None,
    page_bytes: int | None = None,
    page_scope: str = "union",
    page_bytes_per_head: int | None = None,
    mandatory_positions: Sequence[int] = (),
    mandatory_pages: Sequence[int] = (),
    sink_tokens: int = 0,
    recent_tokens: int = 0,
    question_end: int | None = None,
    question_window: int = 8,
    sentence_positions: Sequence[int] = (),
    selection_indices: Sequence[int] = (),
    n_stratified: int = 8,
    revisit_positions: Sequence[int] = (),
    revisit_queries: torch.Tensor | None = None,
    include_horizon: bool = False,
    horizon_positions: Sequence[int] = (),
    horizon_queries: torch.Tensor | None = None,
    rotate_horizon: bool = False,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    validation_indices: Sequence[int] | None = None,
    n_validation: int = 4,
    lambda_retained: float = 0.1,
    epsilon_rms: float = 1e-12,
    scale: float | None = None,
    swap: bool = True,
    pair_swap: bool = False,
    swap_passes: int | None = None,
    seed: int = 0,
    num_layers: int = 1,
    dtype: torch.dtype = torch.float64,
) -> CoverPlan:
    """Select a page cover for multiple probes under a physical byte budget.

    ``q``/``k``/``v`` are one layer's tensors: ``q`` is ``[L, H, D]``, ``k``/``v`` are
    ``[L, G, D]`` with ``H % G == 0`` and GQA mapping ``h -> h // (H // G)``.  Probe construction
    follows :func:`build_probes`; scoring is per query head.  ``page_scope`` chooses what is
    stored:

    * ``"union"`` (default, backward compatible): one page set shared by every native KV head;
      bytes are the union of physical pages counted once.
    * ``"kv_head"``: each native KV head selects its own page set with the same greedy/worst-
      response objective restricted to that head's query heads and a per-head page budget of
      ``budget_pages`` (the union-mode page-set count, i.e. the same retained slots per head).
      Mandatory pages are taken per head.  ``bytes = sum_h pages_h * page_bytes_per_head`` with
      ``page_bytes_per_head = 2 * block_size * D * item_bytes``; the union of page ids may span
      more pages than one shared set, so it is reported separately
      (``union_page_set_bytes``) and must not be used as the physical cost.

    ``budget_pages`` and/or ``budget_bytes`` set the constraint (when both are supplied the
    tighter one wins); when ``page_bytes`` is omitted it is derived from the native KV geometry
    (``2 * num_layers * G * block_size * D * element_bytes``).  ``scale`` defaults to the usual
    ``head_dim ** -0.5``; pass ``1.0`` when ``q``/``k`` already carry an explicit logit scale.

    Mandatory pages come from explicit ``mandatory_pages`` plus the pages of
    ``mandatory_positions``, ``sink_tokens`` and ``recent_tokens``.  If they alone exceed the
    budget, :class:`MandatoryOverflowError` is raised: a compiler may not silently drop them or
    silently overspend.

    Returns a :class:`CoverPlan` with the page set(s), original token positions, byte
    accounting, and per-probe/per-head selection and held-out errors, plus the attention-mass
    baseline for comparison.  ``selected_pages_per_head`` / ``original_positions_per_head`` are
    the per-KV-head selections (all identical when ``page_scope="union"``);
    ``selected_pages``/``original_positions`` are their union.
    """
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("q must be [L,H,D] and k/v must be [L,G,D]")
    if page_scope not in ("union", "kv_head"):
        raise ValueError(f'page_scope must be "union" or "kv_head", got {page_scope!r}')
    length = int(q.shape[0])
    if length == 0:
        raise ValueError("cannot compile an empty prompt")
    if int(k.shape[0]) != length:
        raise ValueError(f"k has {int(k.shape[0])} positions, q has {length}")
    n_heads = int(q.shape[1])
    n_kv_heads = int(k.shape[1])
    head_dim = int(q.shape[2])
    if n_heads % n_kv_heads:
        raise ValueError(f"n_heads {n_heads} must be a multiple of n_kv_heads {n_kv_heads}")
    n_pages = (length + int(block_size) - 1) // int(block_size)

    element_bytes = 8 if dtype == torch.float64 else int(q.element_size())
    geometry_page_bytes_per_head = int(2 * int(num_layers) * int(block_size) * head_dim
                                       * element_bytes)
    if page_bytes is None:
        page_bytes = geometry_page_bytes_per_head * n_kv_heads
    page_bytes = int(page_bytes)
    if page_bytes <= 0:
        raise ValueError(f"page_bytes must be positive, got {page_bytes}")
    if page_scope == "kv_head":
        # The task's byte contract: one KV head's page is 2 * block_size * D * item_bytes.
        # ``page_bytes`` must then be that page across all native KV heads.  The physical item
        # size is the KV storage's element size, not the compiler's float64 working dtype.
        stored_page_bytes = int(2 * int(num_layers) * int(block_size) * head_dim
                                * int(k.element_size()))
        per_head = (int(page_bytes_per_head) if page_bytes_per_head is not None
                    else stored_page_bytes)
        if per_head <= 0:
            raise ValueError(f"page_bytes_per_head must be positive, got {per_head}")
        if per_head * n_kv_heads != page_bytes:
            raise ValueError(
                f'page_scope="kv_head" needs page_bytes == n_kv_heads * page_bytes_per_head: '
                f"{page_bytes} != {n_kv_heads} * {per_head} (KV storage element size "
                f"{int(k.element_size())}). Pass the all-head page size (the documented "
                "page_bytes), omit it, or pass page_bytes_per_head explicitly.")
        page_bytes_per_head = per_head
    else:
        page_bytes_per_head = (page_bytes // n_kv_heads if page_bytes % n_kv_heads == 0
                               else geometry_page_bytes_per_head)

    if budget_pages is None and budget_bytes is None:
        raise ValueError("supply budget_pages and/or budget_bytes")
    if budget_pages is not None and int(budget_pages) < 0:
        raise ValueError(f"budget_pages must be non-negative, got {budget_pages}")
    if budget_bytes is not None and int(budget_bytes) < 0:
        raise ValueError(f"budget_bytes must be non-negative, got {budget_bytes}")
    if budget_bytes is None:
        budget_bytes = int(budget_pages) * page_bytes
    budget_bytes = int(budget_bytes)
    requested_pages = n_pages if budget_pages is None else int(budget_pages)
    max_pages_by_bytes = budget_bytes // page_bytes
    budget_pages = min(requested_pages, max_pages_by_bytes, n_pages)

    # One shared *page set* is one page per native KV head, and costs
    # ``budget_pages * page_bytes``.  A per-KV-head budget of ``budget_pages`` pages costs
    # ``n_kv_heads * budget_pages * page_bytes_per_head`` = the same bytes, i.e. the same
    # retained slots per head (``budget_pages * block_size``).  So in kv_head mode the
    # number of pages per head equals the union-mode page-set count.
    budget_pages_per_head = int(budget_pages)

    mandatory: set[int] = set()
    for page in mandatory_pages:
        page = int(page)
        if page < 0 or page >= n_pages:
            raise ValueError(f"mandatory page {page} outside [0, {n_pages})")
        mandatory.add(page)
    mandatory_positions = list(mandatory_positions)
    for token in range(min(length, max(0, int(sink_tokens)))):
        mandatory_positions.append(token)
    for token in range(max(0, length - int(recent_tokens)), length):
        mandatory_positions.append(token)
    for position in mandatory_positions:
        position = int(position)
        if position < 0 or position >= length:
            raise ValueError(f"mandatory position {position} outside [0, {length})")
        mandatory.add(position // int(block_size))
    scope_note = " (per KV head)" if page_scope == "kv_head" else ""
    if len(mandatory) > budget_pages:
        raise MandatoryOverflowError(
            f"{len(mandatory)} mandatory pages {sorted(mandatory)} exceed the "
            f"{budget_pages}-page budget{scope_note} "
            f"({budget_pages * page_bytes_per_head} bytes per KV head)")
    if len(mandatory) * page_bytes > budget_bytes:
        raise MandatoryOverflowError(
            f"{len(mandatory)} mandatory pages need {len(mandatory) * page_bytes} bytes, "
            f"budget is {budget_bytes}")

    selection_probes, validation_probes = build_probes(
        q,
        question_end=question_end,
        question_window=int(question_window),
        sentence_positions=sentence_positions,
        selection_indices=selection_indices,
        n_stratified=int(n_stratified),
        revisit_positions=revisit_positions,
        revisit_queries=revisit_queries,
        include_horizon=include_horizon,
        horizon_positions=horizon_positions,
        horizon_queries=horizon_queries,
        rotate_horizon=rotate_horizon,
        cos=cos,
        sin=sin,
        validation_indices=validation_indices,
        n_validation=int(n_validation),
        seed=int(seed),
    )

    selection_stats = page_statistics(
        selection_probes.queries, k, v, block_size=int(block_size),
        positions=selection_probes.positions, scale=scale, dtype=dtype)
    validation_stats = (
        page_statistics(validation_probes.queries, k, v, block_size=int(block_size),
                        positions=validation_probes.positions, scale=scale, dtype=dtype)
        if validation_probes.n_probes else None)

    head_bounds = _kv_head_bounds(n_heads, n_kv_heads)
    if page_scope == "kv_head":
        group_stats = [_head_page_stats(selection_stats, bound) for bound in head_bounds]
        outcomes = [
            _greedy_cover(
                stats,
                budget_pages=int(budget_pages_per_head),
                mandatory_pages=sorted(mandatory),
                lambda_retained=float(lambda_retained),
                epsilon_rms=float(epsilon_rms),
                swap=bool(swap),
                pair_swap=bool(pair_swap),
                swap_passes=swap_passes,
            )
            for stats in group_stats
        ]
        pages_per_head = tuple(outcome.selected for outcome in outcomes)
    else:
        outcomes = [
            _greedy_cover(
                selection_stats,
                budget_pages=int(budget_pages),
                mandatory_pages=sorted(mandatory),
                lambda_retained=float(lambda_retained),
                epsilon_rms=float(epsilon_rms),
                swap=bool(swap),
                pair_swap=bool(pair_swap),
                swap_passes=swap_passes,
            )
        ]
        pages_per_head = tuple(outcomes[0].selected for _ in head_bounds)
    selected = tuple(sorted({int(page) for pages in pages_per_head for page in pages}))
    original_positions_per_head = tuple(
        _page_token_positions(pages, int(block_size), length) for pages in pages_per_head)
    original_positions = tuple(sorted({position for row in original_positions_per_head
                                       for position in row}))
    page_counts_per_head = tuple(len(pages) for pages in pages_per_head)
    slots_per_head = tuple(len(row) for row in original_positions_per_head)
    slots_total = int(sum(slots_per_head))
    total_page_pairs = int(sum(page_counts_per_head))
    union_pages = len(selected)
    union_page_set_bytes = union_pages * page_bytes
    union_bytes = total_page_pairs * page_bytes_per_head

    if page_scope == "kv_head":
        selection_errors_t = normalized_errors_per_head(
            selection_stats, pages_per_head, epsilon_rms=float(epsilon_rms))
        selection_mass = retained_mass_per_head(selection_stats, pages_per_head)
    else:
        selection_errors_t = normalized_errors(selection_stats, selected,
                                                epsilon_rms=float(epsilon_rms))
        selection_mass = retained_mass(selection_stats, selected)
    selection_errors = tuple(float(x) for x in selection_errors_t.reshape(-1).tolist())
    selection_per_probe = tuple(
        float(x) for x in selection_errors_t.max(dim=1).values.tolist())
    selection_worst = float(selection_errors_t.max().item()) if selection_errors_t.numel() \
        else 0.0
    selection_mean = float(selection_errors_t.mean().item()) if selection_errors_t.numel() \
        else 0.0
    min_mass = float(selection_mass.min().item()) if selection_mass.numel() else 0.0
    selection_objective = objective_value(selection_errors_t, selection_mass,
                                          lambda_retained=float(lambda_retained))

    if validation_stats is not None:
        if page_scope == "kv_head":
            validation_errors_t = normalized_errors_per_head(
                validation_stats, pages_per_head, epsilon_rms=float(epsilon_rms))
        else:
            validation_errors_t = normalized_errors(validation_stats, selected,
                                                    epsilon_rms=float(epsilon_rms))
        validation_errors = tuple(float(x)
                                  for x in validation_errors_t.reshape(-1).tolist())
        validation_per_probe = tuple(
            float(x) for x in validation_errors_t.max(dim=1).values.tolist())
        validation_worst = float(validation_errors_t.max().item())
        validation_mean = float(validation_errors_t.mean().item())
    else:
        validation_errors_t = None
        validation_errors = ()
        validation_per_probe = ()
        validation_worst = 0.0
        validation_mean = 0.0

    if page_scope == "kv_head":
        baseline_pages_per_head = tuple(
            attention_mass_select(
                stats, budget_pages=int(budget_pages_per_head),
                mandatory_pages=sorted(mandatory))
            for stats in group_stats)
        baseline_errors_t = normalized_errors_per_head(
            selection_stats, baseline_pages_per_head, epsilon_rms=float(epsilon_rms))
    else:
        baseline_pages = attention_mass_select(
            selection_stats, budget_pages=int(budget_pages),
            mandatory_pages=sorted(mandatory))
        baseline_pages_per_head = tuple(baseline_pages for _ in head_bounds)
        baseline_errors_t = normalized_errors(selection_stats, baseline_pages,
                                              epsilon_rms=float(epsilon_rms))
    baseline_pages = tuple(sorted({int(page) for pages in baseline_pages_per_head
                                   for page in pages}))
    baseline_selection_errors = tuple(
        float(x) for x in baseline_errors_t.reshape(-1).tolist())
    baseline_selection_worst = (float(baseline_errors_t.max().item())
                                if baseline_errors_t.numel() else 0.0)
    if validation_stats is not None:
        if page_scope == "kv_head":
            baseline_validation_t = normalized_errors_per_head(
                validation_stats, baseline_pages_per_head, epsilon_rms=float(epsilon_rms))
        else:
            baseline_validation_t = normalized_errors(
                validation_stats, baseline_pages, epsilon_rms=float(epsilon_rms))
        baseline_validation_errors = tuple(
            float(x) for x in baseline_validation_t.reshape(-1).tolist())
        baseline_validation_worst = float(baseline_validation_t.max().item())
    else:
        baseline_validation_errors = ()
        baseline_validation_worst = 0.0

    greedy_adds = tuple(page for outcome in outcomes for page in outcome.greedy_adds)
    swaps = tuple(pair for outcome in outcomes for pair in outcome.swaps)
    pair_swaps = tuple(pair for outcome in outcomes for pair in outcome.pair_swaps)
    pair_swaps_considered = int(sum(outcome.pair_swaps_considered for outcome in outcomes))

    return CoverPlan(
        selected_pages=tuple(selected),
        mandatory_pages=tuple(sorted(mandatory)),
        original_positions=original_positions,
        union_bytes=union_bytes,
        page_bytes=page_bytes,
        page_bytes_per_head=int(page_bytes_per_head),
        budget_pages_per_head=int(budget_pages_per_head),
        budget_bytes=budget_bytes,
        budget_pages=int(budget_pages),
        block_size=int(block_size),
        length=length,
        n_pages=n_pages,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        seed=int(seed),
        lambda_retained=float(lambda_retained),
        selection_probe_positions=selection_probes.positions,
        selection_probe_labels=selection_probes.labels,
        validation_probe_positions=validation_probes.positions,
        validation_probe_labels=validation_probes.labels,
        selection_errors=selection_errors,
        selection_per_probe_worst=selection_per_probe,
        selection_worst_error=selection_worst,
        selection_mean_error=selection_mean,
        selection_objective=selection_objective,
        min_retained_mass=min_mass,
        validation_errors=validation_errors,
        validation_per_probe_worst=validation_per_probe,
        validation_worst_error=validation_worst,
        validation_mean_error=validation_mean,
        mass_baseline_pages=baseline_pages,
        mass_baseline_selection_errors=baseline_selection_errors,
        mass_baseline_selection_worst_error=baseline_selection_worst,
        mass_baseline_validation_errors=baseline_validation_errors,
        mass_baseline_validation_worst_error=baseline_validation_worst,
        greedy_adds=greedy_adds,
        swaps=swaps,
        pair_swaps=pair_swaps,
        pair_swaps_considered=pair_swaps_considered,
        pair_swap_enabled=bool(pair_swap),
        page_scope=page_scope,
        selected_pages_per_head=pages_per_head,
        page_counts_per_head=page_counts_per_head,
        original_positions_per_head=original_positions_per_head,
        slots_per_head=slots_per_head,
        slots_total=slots_total,
        union_pages=union_pages,
        union_page_set_bytes=union_page_set_bytes,
        total_page_pairs=total_page_pairs,
        mass_baseline_pages_per_head=baseline_pages_per_head,
    )
