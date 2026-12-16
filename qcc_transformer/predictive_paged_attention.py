"""Predictive query-conditioned paging over a lossless cold KV address space.

The strict geometric certificate is sound but empirically too conservative to
serve as the common fast path. PredictivePagedKVBank separates correctness of
the cold store from the page-discovery policy:

* cold KV is never destroyed;
* a compact summary table ranks pages for the current query;
* selected pages are loaded and attended exactly;
* later queries may page in a completely different working set.

The predictor is intentionally zero-parameter. Per-layer policy/budget profiles
can be calibrated offline without modifying model weights.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .certified_paged_attention import CertifiedPagedKVBank
from .paged_attention import PagedKVBank


@dataclass(frozen=True)
class PredictiveDecodeReport:
    active_page_ids: tuple[int, ...]
    logical_tokens_before: int
    score_mode: str
    requested_budget_fraction: float | None
    requested_budget_pages: int | None
    page_fraction_touched: float
    summary_selected_mass: float
    summary_entropy: float
    score_margin: float
    page_faults: int
    cache_hits: int
    bytes_transferred: int
    resident_tokens: int
    peak_resident_tokens: int
    all_history_touched: bool


@dataclass(frozen=True)
class PrototypePageSummary:
    page_id: int
    centroids: torch.Tensor
    log_counts: torch.Tensor


class PredictivePagedKVBank(CertifiedPagedKVBank):
    """Summary-ranked exact attention over a recoverable cold KV store."""

    _VALID_MODES = {"center", "safe_upper_bound", "proto2"}

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._prototype2: dict[int, PrototypePageSummary] = {}

    def clear(self) -> None:
        super().clear()
        self._prototype2.clear()

    @staticmethod
    def _deterministic_kmeans(
        keys: torch.Tensor,
        clusters: int = 2,
        steps: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Small deterministic page-local mixture used only for metadata."""
        keys = keys.float()
        n = int(keys.shape[0])
        r = min(int(clusters), n)
        if r <= 0:
            raise ValueError("cannot summarize an empty page")
        if r == n:
            return keys.clone(), torch.ones(n, dtype=torch.long)

        mean = keys.mean(dim=0)
        first = int(
            torch.argmin(
                torch.linalg.vector_norm(keys - mean, dim=-1)
            ).item()
        )
        chosen = [first]
        while len(chosen) < r:
            centers = keys[torch.tensor(chosen)]
            dist = torch.cdist(keys, centers).amin(dim=1)
            dist[torch.tensor(chosen)] = -1
            chosen.append(int(torch.argmax(dist).item()))
        centers = keys[torch.tensor(chosen)].clone()

        assign = torch.zeros(n, dtype=torch.long)
        for _ in range(steps):
            assign = torch.cdist(keys, centers).argmin(dim=1)
            updated = []
            for j in range(r):
                mask = assign == j
                updated.append(
                    keys[mask].mean(dim=0)
                    if mask.any()
                    else centers[j]
                )
            new_centers = torch.stack(updated)
            if torch.allclose(new_centers, centers):
                centers = new_centers
                break
            centers = new_centers
        counts = torch.bincount(assign, minlength=r)
        return centers, counts

    @classmethod
    def _prototype_summary(
        cls,
        page,
    ) -> PrototypePageSummary:
        centers = []
        logs = []
        keys = page.keys.float().cpu()
        for head in range(int(keys.shape[0])):
            c, counts = cls._deterministic_kmeans(keys[head], 2)
            centers.append(c)
            # An empty cluster contributes zero mass. log(0) = -inf keeps
            # logsumexp exact for repeated keys without inventing a token.
            logs.append(torch.log(counts.float()))
        return PrototypePageSummary(
            page_id=page.page_id,
            centroids=torch.stack(centers).to(page.keys.dtype),
            log_counts=torch.stack(logs),
        )

    def append(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[int, ...]:
        created = super().append(keys, values)
        for pid in created:
            self._prototype2[pid] = self._prototype_summary(self._pages[pid])
        return created

    def _page_scores(
        self,
        query_cpu: torch.Tensor,
        *,
        mode: str,
        scale: float,
    ) -> dict[int, float]:
        if mode not in self._VALID_MODES:
            raise ValueError(
                f"score_mode must be one of {sorted(self._VALID_MODES)}"
            )
        qh = int(query_cpu.shape[0])
        scores: dict[int, float] = {}
        for pid, summary in self._summaries.items():
            if mode == "safe_upper_bound":
                per_head = self._log_z_upper(query_cpu, summary, scale)
            elif mode == "proto2":
                mixture = self._prototype2[pid]
                kvh = int(mixture.centroids.shape[0])
                if qh % kvh:
                    raise ValueError(
                        "query_heads must be an integer multiple of kv_heads"
                    )
                group = qh // kvh
                centers = mixture.centroids.repeat_interleave(
                    group, dim=0
                ).float()
                log_counts = mixture.log_counts.repeat_interleave(
                    group, dim=0
                )
                logits = torch.einsum(
                    "hd,hrd->hr",
                    query_cpu.float(),
                    centers,
                ) * scale
                per_head = torch.logsumexp(
                    logits + log_counts,
                    dim=-1,
                )
            else:
                center = self._repeat_head_summary(summary.key_center, qh)
                per_head = (
                    (query_cpu * center).sum(dim=-1) * scale
                    + math.log(summary.tokens)
                )
            # A physical page is shared by all attention heads. Rank it by the
            # head that needs it most instead of averaging away head-specific
            # evidence.
            scores[pid] = float(per_head.max().item())
        return scores

    @staticmethod
    def _summary_diagnostics(
        scores: dict[int, float],
        selected: set[int],
    ) -> tuple[float, float, float]:
        if not scores:
            return 1.0, 0.0, math.inf
        ids = sorted(scores)
        logits = torch.tensor([scores[i] for i in ids], dtype=torch.float64)
        probs = torch.softmax(logits, dim=0)
        selected_mass = float(
            probs[
                torch.tensor([i in selected for i in ids], dtype=torch.bool)
            ].sum().item()
        )
        entropy = float(
            -(probs * torch.log(probs.clamp_min(1e-30))).sum().item()
        )
        ordered = torch.sort(logits, descending=True).values
        margin = (
            float((ordered[0] - ordered[1]).item())
            if ordered.numel() > 1
            else math.inf
        )
        return selected_mass, entropy, margin

    def attend_decode_predictive(
        self,
        query: torch.Tensor,
        current_keys: torch.Tensor,
        current_values: torch.Tensor,
        *,
        score_mode: str = "center",
        budget_fraction: float | None = None,
        budget_pages: int | None = None,
        min_recent_pages: int = 0,
        scale: float | None = None,
    ) -> tuple[torch.Tensor, PredictiveDecodeReport]:
        """One-token decode with a summary-predicted historical working set.

        Exactly one of budget_fraction or budget_pages may be given. If neither
        is supplied, budget_fraction defaults to 0.1. The current token is always
        included exactly and does not count against the historical page budget.
        """
        if query.ndim != 2:
            raise ValueError("query must have shape [query_heads, key_dim]")
        if current_keys.ndim != 2 or current_values.ndim != 2:
            raise ValueError(
                "current_keys/current_values must have shape [kv_heads, dim]"
            )
        if budget_fraction is not None and budget_pages is not None:
            raise ValueError(
                "provide at most one of budget_fraction and budget_pages"
            )
        if budget_fraction is None and budget_pages is None:
            budget_fraction = 0.1
        if budget_fraction is not None and not (0.0 < budget_fraction <= 1.0):
            raise ValueError("budget_fraction must be in (0, 1]")
        if budget_pages is not None and budget_pages < 0:
            raise ValueError("budget_pages must be non-negative")
        if min_recent_pages < 0:
            raise ValueError("min_recent_pages must be non-negative")

        ck = current_keys[:, None, :]
        cv = current_values[:, None, :]
        self._validate_kv(ck, cv)
        assert self._key_dim is not None and self._kv_heads is not None
        if int(query.shape[1]) != self._key_dim:
            raise ValueError("query dimension does not match stored keys")
        qh = int(query.shape[0])
        if qh % self._kv_heads:
            raise ValueError(
                "query_heads must be an integer multiple of kv_heads"
            )
        scale = float(
            1.0 / math.sqrt(self._key_dim)
            if scale is None
            else scale
        )

        query_cpu = query.detach().float().cpu()
        scores = self._page_scores(
            query_cpu,
            mode=score_mode,
            scale=scale,
        )
        page_ids = sorted(self._pages)
        total_pages = len(page_ids)
        if budget_pages is not None:
            target = min(total_pages, int(budget_pages))
        else:
            assert budget_fraction is not None
            target = (
                0
                if total_pages == 0
                else min(
                    total_pages,
                    max(1, math.ceil(budget_fraction * total_pages)),
                )
            )

        recent = (
            page_ids[-min(min_recent_pages, total_pages):]
            if min_recent_pages
            else []
        )
        # Forced recent pages are part of the total budget where possible. If
        # min_recent_pages exceeds the requested budget, honoring recency wins.
        target = max(target, len(recent))
        selected: list[int] = list(recent)
        selected_set = set(selected)
        ranked = sorted(
            (pid for pid in page_ids if pid not in selected_set),
            key=lambda pid: (scores[pid], pid),
            reverse=True,
        )
        for pid in ranked:
            if len(selected) >= target:
                break
            selected.append(pid)
            selected_set.add(pid)

        start_faults = self._page_faults
        start_hits = self._cache_hits
        start_bytes = self._bytes_transferred

        q = query.detach().to(self.resident_device).float()[:, None, :]
        current_k = self._expand_kv_heads(
            ck.detach().to(self.resident_device),
            qh,
        )
        current_v = self._expand_kv_heads(
            cv.detach().to(self.resident_device),
            qh,
        )
        running_max, running_z, running_num = self._partition(
            q,
            current_k,
            current_v,
            scale=scale,
            mask=None,
        )
        running_max = running_max[:, 0]
        running_z = running_z[:, 0]
        running_num = running_num[:, 0, :]

        for pid in selected:
            k, v = self._ensure_resident(pid)
            k = self._expand_kv_heads(k, qh)
            v = self._expand_kv_heads(v, qh)
            part_max, part_z, part_num = self._partition(
                q,
                k,
                v,
                scale=scale,
                mask=None,
            )
            running_max, running_z, running_num = self._combine(
                running_max,
                running_z,
                running_num,
                part_max[:, 0],
                part_z[:, 0],
                part_num[:, 0, :],
            )

        output = running_num / running_z[:, None]
        selected_mass, entropy, margin = self._summary_diagnostics(
            scores,
            selected_set,
        )
        report = PredictiveDecodeReport(
            active_page_ids=tuple(selected),
            logical_tokens_before=self.logical_tokens,
            score_mode=score_mode,
            requested_budget_fraction=budget_fraction,
            requested_budget_pages=budget_pages,
            page_fraction_touched=(
                len(selected) / total_pages if total_pages else 0.0
            ),
            summary_selected_mass=selected_mass,
            summary_entropy=entropy,
            score_margin=margin,
            page_faults=self._page_faults - start_faults,
            cache_hits=self._cache_hits - start_hits,
            bytes_transferred=self._bytes_transferred - start_bytes,
            resident_tokens=self.resident_tokens,
            peak_resident_tokens=self.peak_resident_tokens,
            all_history_touched=len(selected_set) == total_pages,
        )
        return output, report

    def attend_decode_with_pages(
        self,
        query: torch.Tensor,
        current_keys: torch.Tensor,
        current_values: torch.Tensor,
        page_ids,
        *,
        scale: float | None = None,
    ) -> tuple[torch.Tensor, PredictiveDecodeReport]:
        """Decode over an externally routed physical page set.

        This is the consumer path for a shared cross-layer page table. Page ids
        are selected once by a routing layer, while each consumer layer still
        performs exact attention over its own K/V tensors at those positions.
        """
        if query.ndim != 2:
            raise ValueError("query must have shape [query_heads, key_dim]")
        if current_keys.ndim != 2 or current_values.ndim != 2:
            raise ValueError(
                "current_keys/current_values must have shape [kv_heads, dim]"
            )
        ck = current_keys[:, None, :]
        cv = current_values[:, None, :]
        self._validate_kv(ck, cv)
        assert self._key_dim is not None and self._kv_heads is not None
        if int(query.shape[1]) != self._key_dim:
            raise ValueError("query dimension does not match stored keys")
        qh = int(query.shape[0])
        if qh % self._kv_heads:
            raise ValueError(
                "query_heads must be an integer multiple of kv_heads"
            )
        scale = float(
            1.0 / math.sqrt(self._key_dim)
            if scale is None
            else scale
        )

        selected = []
        seen = set()
        for raw in page_ids:
            pid = int(raw)
            if pid in seen:
                continue
            if pid not in self._pages:
                raise IndexError(f"shared route page {pid} is not present")
            selected.append(pid)
            seen.add(pid)

        start_faults = self._page_faults
        start_hits = self._cache_hits
        start_bytes = self._bytes_transferred

        q = query.detach().to(self.resident_device).float()[:, None, :]
        current_k = self._expand_kv_heads(
            ck.detach().to(self.resident_device),
            qh,
        )
        current_v = self._expand_kv_heads(
            cv.detach().to(self.resident_device),
            qh,
        )
        running_max, running_z, running_num = self._partition(
            q,
            current_k,
            current_v,
            scale=scale,
            mask=None,
        )
        running_max = running_max[:, 0]
        running_z = running_z[:, 0]
        running_num = running_num[:, 0, :]

        for pid in selected:
            k, v = self._ensure_resident(pid)
            k = self._expand_kv_heads(k, qh)
            v = self._expand_kv_heads(v, qh)
            part_max, part_z, part_num = self._partition(
                q,
                k,
                v,
                scale=scale,
                mask=None,
            )
            running_max, running_z, running_num = self._combine(
                running_max,
                running_z,
                running_num,
                part_max[:, 0],
                part_z[:, 0],
                part_num[:, 0, :],
            )

        output = running_num / running_z[:, None]
        total_pages = len(self._pages)
        report = PredictiveDecodeReport(
            active_page_ids=tuple(selected),
            logical_tokens_before=self.logical_tokens,
            score_mode="shared_route",
            requested_budget_fraction=None,
            requested_budget_pages=len(selected),
            page_fraction_touched=(
                len(selected) / total_pages if total_pages else 0.0
            ),
            summary_selected_mass=float("nan"),
            summary_entropy=float("nan"),
            score_margin=float("nan"),
            page_faults=self._page_faults - start_faults,
            cache_hits=self._cache_hits - start_hits,
            bytes_transferred=self._bytes_transferred - start_bytes,
            resident_tokens=self.resident_tokens,
            peak_resident_tokens=self.peak_resident_tokens,
            all_history_touched=len(selected) == total_pages,
        )
        return output, report

    def attend_decode_with_pages_and_append(
        self,
        query: torch.Tensor,
        current_keys: torch.Tensor,
        current_values: torch.Tensor,
        page_ids,
        **kwargs,
    ) -> tuple[torch.Tensor, PredictiveDecodeReport]:
        output, report = self.attend_decode_with_pages(
            query,
            current_keys,
            current_values,
            page_ids,
            **kwargs,
        )
        self.append(
            current_keys[:, None, :],
            current_values[:, None, :],
        )
        return output, report

    def attend_decode_predictive_and_append(
        self,
        query: torch.Tensor,
        current_keys: torch.Tensor,
        current_values: torch.Tensor,
        **kwargs,
    ) -> tuple[torch.Tensor, PredictiveDecodeReport]:
        output, report = self.attend_decode_predictive(
            query,
            current_keys,
            current_values,
            **kwargs,
        )
        self.append(
            current_keys[:, None, :],
            current_values[:, None, :],
        )
        return output, report


class Proto2PagedKVBank(PagedKVBank):
    """Minimal predictive bank: lossless cold KV plus only two key prototypes.

    It intentionally carries no certificate, key box, value ball, or per-page
    value metadata. Shared-route consumers need no index at all; a router layer
    uses this class when proto2 is its only discovery policy.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._prototype2: dict[int, PrototypePageSummary] = {}

    def clear(self) -> None:
        super().clear()
        self._prototype2.clear()

    @property
    def index_nbytes(self) -> int:
        return sum(
            summary.centroids.numel() * summary.centroids.element_size()
            + summary.log_counts.numel() * summary.log_counts.element_size()
            for summary in self._prototype2.values()
        )

    def append(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[int, ...]:
        created = super().append(keys, values)
        for pid in created:
            self._prototype2[pid] = PredictivePagedKVBank._prototype_summary(
                self._pages[pid]
            )
        return created

    def _page_scores_proto2(
        self,
        query_cpu: torch.Tensor,
        scale: float,
    ) -> dict[int, float]:
        qh = int(query_cpu.shape[0])
        scores: dict[int, float] = {}
        for pid, mixture in self._prototype2.items():
            kvh = int(mixture.centroids.shape[0])
            if qh % kvh:
                raise ValueError(
                    "query_heads must be an integer multiple of kv_heads"
                )
            group = qh // kvh
            centers = mixture.centroids.repeat_interleave(
                group, dim=0
            ).float()
            log_counts = mixture.log_counts.repeat_interleave(
                group, dim=0
            )
            logits = torch.einsum(
                "hd,hrd->hr",
                query_cpu.float(),
                centers,
            ) * scale
            per_head = torch.logsumexp(
                logits + log_counts,
                dim=-1,
            )
            scores[pid] = float(per_head.max().item())
        return scores

    def attend_decode_predictive(
        self,
        query: torch.Tensor,
        current_keys: torch.Tensor,
        current_values: torch.Tensor,
        *,
        score_mode: str = "proto2",
        budget_fraction: float | None = None,
        budget_pages: int | None = None,
        min_recent_pages: int = 0,
        scale: float | None = None,
    ) -> tuple[torch.Tensor, PredictiveDecodeReport]:
        if score_mode != "proto2":
            raise ValueError("Proto2PagedKVBank supports only score_mode='proto2'")
        if query.ndim != 2:
            raise ValueError("query must have shape [query_heads, key_dim]")
        if budget_fraction is not None and budget_pages is not None:
            raise ValueError(
                "provide at most one of budget_fraction and budget_pages"
            )
        if budget_fraction is None and budget_pages is None:
            budget_fraction = 0.1
        if budget_fraction is not None and not (0.0 < budget_fraction <= 1.0):
            raise ValueError("budget_fraction must be in (0, 1]")
        if budget_pages is not None and budget_pages < 0:
            raise ValueError("budget_pages must be non-negative")
        if min_recent_pages < 0:
            raise ValueError("min_recent_pages must be non-negative")

        ck = current_keys[:, None, :]
        cv = current_values[:, None, :]
        self._validate_kv(ck, cv)
        assert self._key_dim is not None
        if int(query.shape[1]) != self._key_dim:
            raise ValueError("query dimension does not match stored keys")
        scale = float(
            1.0 / math.sqrt(self._key_dim)
            if scale is None
            else scale
        )

        scores = self._page_scores_proto2(
            query.detach().float().cpu(),
            scale,
        )
        page_ids = sorted(self._pages)
        total_pages = len(page_ids)
        if budget_pages is not None:
            target = min(total_pages, int(budget_pages))
        else:
            assert budget_fraction is not None
            target = (
                0
                if total_pages == 0
                else min(
                    total_pages,
                    max(1, math.ceil(budget_fraction * total_pages)),
                )
            )

        recent = (
            page_ids[-min(min_recent_pages, total_pages):]
            if min_recent_pages
            else []
        )
        target = max(target, len(recent))
        selected = list(recent)
        selected_set = set(selected)
        ranked = sorted(
            (pid for pid in page_ids if pid not in selected_set),
            key=lambda pid: (scores[pid], pid),
            reverse=True,
        )
        for pid in ranked:
            if len(selected) >= target:
                break
            selected.append(pid)
            selected_set.add(pid)

        output, routed = self.attend_decode_pages(
            query,
            current_keys,
            current_values,
            selected,
            scale=scale,
        )
        selected_mass, entropy, margin = (
            PredictivePagedKVBank._summary_diagnostics(
                scores,
                selected_set,
            )
        )
        return output, PredictiveDecodeReport(
            active_page_ids=routed.active_page_ids,
            logical_tokens_before=routed.logical_tokens_before,
            score_mode="proto2",
            requested_budget_fraction=budget_fraction,
            requested_budget_pages=budget_pages,
            page_fraction_touched=routed.page_fraction_touched,
            summary_selected_mass=selected_mass,
            summary_entropy=entropy,
            score_margin=margin,
            page_faults=routed.page_faults,
            cache_hits=routed.cache_hits,
            bytes_transferred=routed.bytes_transferred,
            resident_tokens=routed.resident_tokens,
            peak_resident_tokens=routed.peak_resident_tokens,
            all_history_touched=routed.all_history_touched,
        )

    def attend_decode_predictive_and_append(
        self,
        query: torch.Tensor,
        current_keys: torch.Tensor,
        current_values: torch.Tensor,
        **kwargs,
    ) -> tuple[torch.Tensor, PredictiveDecodeReport]:
        output, report = self.attend_decode_predictive(
            query,
            current_keys,
            current_values,
            **kwargs,
        )
        self.append(
            current_keys[:, None, :],
            current_values[:, None, :],
        )
        return output, report
