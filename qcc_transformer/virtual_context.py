"""Virtualized long-context storage with certified semantic paging.

The cold context is lossless and remains addressable across queries. Only
accelerator residency is bounded. Safe page summaries bound both the softmax
mass and the value contribution of unloaded pages, allowing the runtime to
report a rigorous attention-output error bound.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
from typing import Iterable

import torch


@dataclass(frozen=True)
class PageSummary:
    page_id: int
    start: int
    end: int
    key_center: torch.Tensor
    key_radius: float
    key_min: torch.Tensor
    key_max: torch.Tensor
    value_center: torch.Tensor
    value_radius: float
    max_value_norm: float

    @property
    def tokens(self) -> int:
        return self.end - self.start


@dataclass
class ContextPage:
    page_id: int
    start: int
    end: int
    keys: torch.Tensor
    values: torch.Tensor

    @property
    def tokens(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class AttentionReport:
    active_page_ids: tuple[int, ...]
    active_tokens: int
    logical_tokens: int
    omitted_mass_upper_bound: float
    mass_error_upper_bound: float
    value_error_upper_bound: float
    output_error_upper_bound: float
    certified: bool
    epsilon: float
    page_faults: int
    cache_hits: int
    bytes_transferred: int
    resident_tokens: int
    peak_resident_tokens: int
    all_pages_touched: bool


class VirtualContext:
    """Persistent cold KV plus a bounded resident page cache.

    Exact softmax over touched pages is accumulated online. Therefore logical
    context, active pages, and simultaneously resident pages are separate
    quantities.
    """

    def __init__(
        self,
        *,
        page_size: int = 128,
        resident_token_budget: int = 4096,
        cold_device: str | torch.device = "cpu",
        resident_device: str | torch.device = "cpu",
    ) -> None:
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        if resident_token_budget < page_size:
            raise ValueError(
                "resident_token_budget must be at least one full page; "
                "online attention needs one page-sized staging buffer"
            )
        self.page_size = int(page_size)
        self.resident_token_budget = int(resident_token_budget)
        self.cold_device = torch.device(cold_device)
        self.resident_device = torch.device(resident_device)

        self._pages: dict[int, ContextPage] = {}
        self._summaries: dict[int, PageSummary] = {}
        self._resident: OrderedDict[int, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._resident_tokens = 0
        self._peak_resident_tokens = 0
        self._logical_tokens = 0
        self._key_dim: int | None = None
        self._value_dim: int | None = None
        self._global_max_value_norm = 0.0

        self._page_faults = 0
        self._cache_hits = 0
        self._bytes_transferred = 0

    @property
    def logical_tokens(self) -> int:
        return self._logical_tokens

    @property
    def page_count(self) -> int:
        return len(self._pages)

    @property
    def resident_tokens(self) -> int:
        return self._resident_tokens

    @property
    def peak_resident_tokens(self) -> int:
        return self._peak_resident_tokens

    @property
    def resident_page_ids(self) -> tuple[int, ...]:
        return tuple(self._resident.keys())

    @property
    def summaries(self) -> tuple[PageSummary, ...]:
        return tuple(self._summaries[i] for i in sorted(self._summaries))

    def clear(self) -> None:
        self._pages.clear()
        self._summaries.clear()
        self._resident.clear()
        self._resident_tokens = 0
        self._peak_resident_tokens = 0
        self._logical_tokens = 0
        self._key_dim = None
        self._value_dim = None
        self._global_max_value_norm = 0.0
        self._page_faults = 0
        self._cache_hits = 0
        self._bytes_transferred = 0

    def evict_resident(self) -> None:
        self._resident.clear()
        self._resident_tokens = 0

    def append(self, keys: torch.Tensor, values: torch.Tensor) -> tuple[int, ...]:
        if keys.ndim != 2 or values.ndim != 2:
            raise ValueError("keys and values must have shape [tokens, dim]")
        if keys.shape[0] != values.shape[0]:
            raise ValueError("keys and values must have the same token count")
        if keys.shape[0] == 0:
            return ()
        if self._key_dim is None:
            self._key_dim = int(keys.shape[1])
            self._value_dim = int(values.shape[1])
        elif int(keys.shape[1]) != self._key_dim or int(values.shape[1]) != self._value_dim:
            raise ValueError("KV dimensions must stay constant within a VirtualContext")

        created: list[int] = []
        for offset in range(0, int(keys.shape[0]), self.page_size):
            k = (
                keys[offset : offset + self.page_size]
                .detach()
                .to(self.cold_device)
                .contiguous()
                .clone()
            )
            v = (
                values[offset : offset + self.page_size]
                .detach()
                .to(self.cold_device)
                .contiguous()
                .clone()
            )
            page_id = len(self._pages)
            start = self._logical_tokens
            end = start + int(k.shape[0])
            page = ContextPage(page_id=page_id, start=start, end=end, keys=k, values=v)
            self._pages[page_id] = page
            summary = self._summarize(page)
            self._summaries[page_id] = summary
            self._logical_tokens = end
            self._global_max_value_norm = max(
                self._global_max_value_norm,
                summary.max_value_norm,
            )
            created.append(page_id)
        return tuple(created)

    def _summarize(self, page: ContextPage) -> PageSummary:
        k = page.keys.float()
        v = page.values.float()
        key_center = k.mean(dim=0)
        value_center = v.mean(dim=0)
        key_radius = float(torch.linalg.vector_norm(k - key_center, dim=1).max().item())
        value_radius = float(
            torch.linalg.vector_norm(v - value_center, dim=1).max().item()
        )
        return PageSummary(
            page_id=page.page_id,
            start=page.start,
            end=page.end,
            key_center=key_center.cpu(),
            key_radius=key_radius,
            key_min=k.amin(dim=0).cpu(),
            key_max=k.amax(dim=0).cpu(),
            value_center=value_center.cpu(),
            value_radius=value_radius,
            max_value_norm=float(torch.linalg.vector_norm(v, dim=1).max().item()),
        )

    def _log_z_upper(
        self,
        query_cpu: torch.Tensor,
        summary: PageSummary,
        scale: float,
    ) -> float:
        q = query_cpu.float()
        qnorm = float(torch.linalg.vector_norm(q).item())
        ball_ub = (
            float(torch.dot(q, summary.key_center).item())
            + qnorm * summary.key_radius
        )
        box_ub = float(
            torch.where(q >= 0, q * summary.key_max, q * summary.key_min).sum().item()
        )
        logit_ub = scale * min(ball_ub, box_ub)
        return math.log(summary.tokens) + logit_ub

    @staticmethod
    def _value_distance_upper(
        output_cpu: torch.Tensor,
        summary: PageSummary,
    ) -> float:
        return (
            float(torch.linalg.vector_norm(summary.value_center - output_cpu).item())
            + summary.value_radius
        )

    @staticmethod
    def _logsumexp_scalars(xs: Iterable[float]) -> float:
        vals = list(xs)
        if not vals:
            return -math.inf
        m = max(vals)
        if math.isinf(m):
            return m
        return m + math.log(sum(math.exp(x - m) for x in vals))

    @staticmethod
    def _residual_mass_upper(
        log_z_selected: float,
        log_z_unselected_upper: float,
    ) -> float:
        if log_z_unselected_upper == -math.inf:
            return 0.0
        if log_z_selected == -math.inf:
            return 1.0
        delta = log_z_unselected_upper - log_z_selected
        if delta >= 0:
            return 1.0 / (1.0 + math.exp(-min(delta, 700.0)))
        e = math.exp(max(delta, -700.0))
        return e / (1.0 + e)

    @staticmethod
    def _exp_clamped(log_x: float) -> float:
        if log_x == -math.inf:
            return 0.0
        if log_x > 700:
            return math.inf
        return math.exp(log_x)

    def _certificate(
        self,
        *,
        active: set[int],
        page_ids: list[int],
        log_bounds: dict[int, float],
        log_z_selected: float,
        output_cpu: torch.Tensor,
    ) -> tuple[float, float, float, float, dict[int, float]]:
        unseen = [p for p in page_ids if p not in active]
        log_z_unseen_upper = self._logsumexp_scalars(log_bounds[p] for p in unseen)
        residual = self._residual_mass_upper(log_z_selected, log_z_unseen_upper)
        mass_error = 2.0 * self._global_max_value_norm * residual

        contribution_scores: dict[int, float] = {}
        for pid in unseen:
            distance = self._value_distance_upper(
                output_cpu,
                self._summaries[pid],
            )
            contribution_scores[pid] = (
                -math.inf
                if distance == 0.0
                else log_bounds[pid] + math.log(distance)
            )
        log_contrib = self._logsumexp_scalars(contribution_scores.values())
        value_error = self._exp_clamped(log_contrib - log_z_selected)
        return (
            residual,
            mass_error,
            value_error,
            min(mass_error, value_error),
            contribution_scores,
        )

    def _ensure_resident(
        self,
        page_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        if page_id in self._resident:
            pair = self._resident.pop(page_id)
            self._resident[page_id] = pair
            self._cache_hits += 1
            return pair[0], pair[1], False

        page = self._pages[page_id]
        while (
            self._resident
            and self._resident_tokens + page.tokens > self.resident_token_budget
        ):
            old_id, _ = self._resident.popitem(last=False)
            self._resident_tokens -= self._pages[old_id].tokens

        k = page.keys.to(self.resident_device)
        v = page.values.to(self.resident_device)
        self._resident[page_id] = (k, v)
        self._resident_tokens += page.tokens
        self._peak_resident_tokens = max(
            self._peak_resident_tokens,
            self._resident_tokens,
        )
        self._page_faults += 1
        self._bytes_transferred += (
            page.keys.numel() * page.keys.element_size()
            + page.values.numel() * page.values.element_size()
        )
        return k, v, True

    @staticmethod
    def _accumulate_page(
        query: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        scale: float,
        running_max: torch.Tensor | None,
        running_z: torch.Tensor | None,
        running_num: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = torch.mv(keys.float(), query.float()) * scale
        page_max = logits.max()
        if running_max is None:
            new_max = page_max
            weights = torch.exp(logits - new_max)
            return (
                new_max,
                weights.sum(),
                torch.sum(weights[:, None] * values.float(), dim=0),
            )

        assert running_z is not None and running_num is not None
        new_max = torch.maximum(running_max, page_max)
        old_factor = torch.exp(running_max - new_max)
        weights = torch.exp(logits - new_max)
        return (
            new_max,
            running_z * old_factor + weights.sum(),
            running_num * old_factor
            + torch.sum(weights[:, None] * values.float(), dim=0),
        )

    def attend(
        self,
        query: torch.Tensor,
        *,
        epsilon: float = 1e-3,
        max_active_pages: int | None = None,
        min_recent_pages: int = 1,
        scale: float | None = None,
    ) -> tuple[torch.Tensor, AttentionReport]:
        if not self._pages:
            raise RuntimeError("cannot attend an empty VirtualContext")
        if query.ndim != 1:
            raise ValueError("query must have shape [key_dim]")
        if self._key_dim is None or int(query.shape[0]) != self._key_dim:
            raise ValueError("query dimension does not match stored keys")
        if epsilon < 0:
            raise ValueError("epsilon must be non-negative")
        if max_active_pages is not None and max_active_pages <= 0:
            raise ValueError("max_active_pages must be positive when set")
        if min_recent_pages < 0:
            raise ValueError("min_recent_pages must be non-negative")

        key_dim = self._key_dim
        scale = float(
            1.0 / math.sqrt(key_dim)
            if scale is None
            else scale
        )
        if not math.isfinite(scale) or scale < 0:
            raise ValueError("certified attention requires a finite, non-negative scale")
        query_cpu = query.detach().float().cpu()
        query_resident = query.detach().to(self.resident_device).float()

        page_ids = sorted(self._pages)
        log_bounds = {
            pid: self._log_z_upper(
                query_cpu,
                self._summaries[pid],
                scale,
            )
            for pid in page_ids
        }
        mandatory_recent = (
            page_ids[-min(min_recent_pages, len(page_ids)) :]
            if min_recent_pages
            else []
        )

        start_faults = self._page_faults
        start_hits = self._cache_hits
        start_bytes = self._bytes_transferred

        running_max = running_z = running_num = None
        active_list: list[int] = []
        active_set: set[int] = set()
        active_tokens = 0
        residual = 1.0
        mass_error = value_error = error_bound = math.inf

        def add_page(pid: int) -> None:
            nonlocal running_max, running_z, running_num, active_tokens
            k, v, _ = self._ensure_resident(pid)
            running_max, running_z, running_num = self._accumulate_page(
                query_resident,
                k,
                v,
                scale,
                running_max,
                running_z,
                running_num,
            )
            active_list.append(pid)
            active_set.add(pid)
            active_tokens += self._pages[pid].tokens

        for pid in mandatory_recent:
            if (
                max_active_pages is not None
                and len(active_list) >= max_active_pages
            ):
                break
            add_page(pid)

        if not active_list:
            best = max(page_ids, key=lambda pid: log_bounds[pid])
            add_page(best)

        while True:
            assert (
                running_max is not None
                and running_z is not None
                and running_num is not None
            )
            log_z_selected = float(
                (running_max + torch.log(running_z)).item()
            )
            output = running_num / running_z
            (
                residual,
                mass_error,
                value_error,
                error_bound,
                contribution_scores,
            ) = self._certificate(
                active=active_set,
                page_ids=page_ids,
                log_bounds=log_bounds,
                log_z_selected=log_z_selected,
                output_cpu=output.detach().cpu(),
            )

            if (
                error_bound <= epsilon
                or len(active_set) == len(page_ids)
            ):
                break
            if (
                max_active_pages is not None
                and len(active_list) >= max_active_pages
            ):
                break

            unseen = [
                pid for pid in page_ids
                if pid not in active_set
            ]
            next_pid = max(
                unseen,
                key=lambda pid: (
                    contribution_scores[pid],
                    log_bounds[pid],
                ),
            )
            add_page(next_pid)

        output = running_num / running_z
        return output, AttentionReport(
            active_page_ids=tuple(active_list),
            active_tokens=active_tokens,
            logical_tokens=self._logical_tokens,
            omitted_mass_upper_bound=float(residual),
            mass_error_upper_bound=float(mass_error),
            value_error_upper_bound=float(value_error),
            output_error_upper_bound=float(error_bound),
            certified=bool(error_bound <= epsilon),
            epsilon=float(epsilon),
            page_faults=self._page_faults - start_faults,
            cache_hits=self._cache_hits - start_hits,
            bytes_transferred=self._bytes_transferred - start_bytes,
            resident_tokens=self._resident_tokens,
            peak_resident_tokens=self._peak_resident_tokens,
            all_pages_touched=len(active_set) == len(page_ids),
        )

    def attend_full(
        self,
        query: torch.Tensor,
        *,
        scale: float | None = None,
    ) -> torch.Tensor:
        if not self._pages:
            raise RuntimeError("cannot attend an empty VirtualContext")
        if (
            query.ndim != 1
            or self._key_dim is None
            or int(query.shape[0]) != self._key_dim
        ):
            raise ValueError("query dimension does not match stored keys")
        scale = float(
            1.0 / math.sqrt(self._key_dim)
            if scale is None
            else scale
        )
        query_resident = query.detach().to(self.resident_device).float()
        running_max = running_z = running_num = None
        for pid in sorted(self._pages):
            k, v, _ = self._ensure_resident(pid)
            running_max, running_z, running_num = self._accumulate_page(
                query_resident,
                k,
                v,
                scale,
                running_max,
                running_z,
                running_num,
            )
        assert running_num is not None and running_z is not None
        return running_num / running_z

    def cold_page(self, page_id: int) -> ContextPage:
        return self._pages[page_id]
