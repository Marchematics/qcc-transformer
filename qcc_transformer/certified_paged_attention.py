"""Certified query-adaptive paging over a lossless cold KV bank."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .paged_attention import PagedKVBank


@dataclass(frozen=True)
class HeadPageSummary:
    page_id: int
    tokens: int
    key_center: torch.Tensor
    key_radius: torch.Tensor
    key_min: torch.Tensor
    key_max: torch.Tensor
    value_center: torch.Tensor
    value_radius: torch.Tensor
    max_value_norm: torch.Tensor


@dataclass(frozen=True)
class CertifiedDecodeReport:
    active_page_ids: tuple[int, ...]
    logical_tokens_before: int
    max_head_error_upper_bound: float
    head_error_upper_bounds: tuple[float, ...]
    head_mass_upper_bounds: tuple[float, ...]
    certified: bool
    epsilon: float
    page_faults: int
    cache_hits: int
    bytes_transferred: int
    resident_tokens: int
    peak_resident_tokens: int
    all_history_touched: bool


class CertifiedPagedKVBank(PagedKVBank):
    """Paged KV with a sound per-query attention-output certificate.

    Historical context remains lossless in the cold tier.  For a one-token
    autoregressive query, page summaries bound every unloaded page's softmax
    partition and value contribution. Pages are loaded until every query head's
    attention output is certified within epsilon, or until an explicit page cap
    is reached.

    The certificate is on each attention head before the output projection.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._summaries: dict[int, HeadPageSummary] = {}
        self._max_value_norm_by_kv_head: torch.Tensor | None = None

    def clear(self) -> None:
        super().clear()
        self._summaries.clear()
        self._max_value_norm_by_kv_head = None

    @property
    def summaries(self) -> tuple[HeadPageSummary, ...]:
        return tuple(self._summaries[i] for i in sorted(self._summaries))

    @staticmethod
    def _summarize(page) -> HeadPageSummary:
        k = page.keys.float().cpu()
        v = page.values.float().cpu()
        kc = k.mean(dim=1)
        vc = v.mean(dim=1)
        kr = torch.linalg.vector_norm(k - kc[:, None, :], dim=-1).amax(dim=1)
        vr = torch.linalg.vector_norm(v - vc[:, None, :], dim=-1).amax(dim=1)
        return HeadPageSummary(
            page_id=page.page_id,
            tokens=page.tokens,
            key_center=kc,
            key_radius=kr,
            key_min=k.amin(dim=1),
            key_max=k.amax(dim=1),
            value_center=vc,
            value_radius=vr,
            max_value_norm=torch.linalg.vector_norm(v, dim=-1).amax(dim=1),
        )

    def append(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[int, ...]:
        created = super().append(keys, values)
        for pid in created:
            summary = self._summarize(self._pages[pid])
            self._summaries[pid] = summary
            if self._max_value_norm_by_kv_head is None:
                self._max_value_norm_by_kv_head = summary.max_value_norm.clone()
            else:
                self._max_value_norm_by_kv_head = torch.maximum(
                    self._max_value_norm_by_kv_head,
                    summary.max_value_norm,
                )
        return created

    @staticmethod
    def _repeat_head_summary(
        x: torch.Tensor,
        query_heads: int,
    ) -> torch.Tensor:
        kv_heads = int(x.shape[0])
        if query_heads % kv_heads:
            raise ValueError(
                "query_heads must be an integer multiple of kv_heads"
            )
        return x.repeat_interleave(query_heads // kv_heads, dim=0)

    def _log_z_upper(
        self,
        query_cpu: torch.Tensor,
        summary: HeadPageSummary,
        scale: float,
    ) -> torch.Tensor:
        qh = int(query_cpu.shape[0])
        center = self._repeat_head_summary(summary.key_center, qh)
        radius = self._repeat_head_summary(summary.key_radius, qh)
        kmin = self._repeat_head_summary(summary.key_min, qh)
        kmax = self._repeat_head_summary(summary.key_max, qh)
        qnorm = torch.linalg.vector_norm(query_cpu, dim=-1)
        ball = (query_cpu * center).sum(dim=-1) + qnorm * radius
        box = torch.where(
            query_cpu >= 0,
            query_cpu * kmax,
            query_cpu * kmin,
        ).sum(dim=-1)
        return math.log(summary.tokens) + scale * torch.minimum(ball, box)

    def _value_distance_upper(
        self,
        output_cpu: torch.Tensor,
        summary: HeadPageSummary,
    ) -> torch.Tensor:
        qh = int(output_cpu.shape[0])
        center = self._repeat_head_summary(summary.value_center, qh)
        radius = self._repeat_head_summary(summary.value_radius, qh)
        return torch.linalg.vector_norm(
            center - output_cpu,
            dim=-1,
        ) + radius

    @staticmethod
    def _stack_logsumexp(
        tensors: list[torch.Tensor],
        heads: int,
    ) -> torch.Tensor:
        if not tensors:
            return torch.full((heads,), -torch.inf)
        return torch.logsumexp(torch.stack(tensors, dim=0), dim=0)

    def _certificate(
        self,
        *,
        query_cpu: torch.Tensor,
        output_cpu: torch.Tensor,
        log_z_selected: torch.Tensor,
        active: set[int],
        log_bounds: dict[int, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[int, torch.Tensor]]:
        qh = int(query_cpu.shape[0])
        unseen = [pid for pid in self._pages if pid not in active]
        log_unseen_z = self._stack_logsumexp(
            [log_bounds[pid] for pid in unseen],
            qh,
        )
        residual_mass = torch.sigmoid(log_unseen_z - log_z_selected)

        assert self._max_value_norm_by_kv_head is not None
        max_v = self._repeat_head_summary(
            self._max_value_norm_by_kv_head,
            qh,
        )
        # o_full - o_S = m_R (o_R - o_S).  Historical omitted values
        # satisfy ||o_R|| <= max_v, while o_S is known exactly and may
        # include a current token whose norm exceeds every cold value.
        # This form is sound without assuming the current value obeys the
        # historical norm bound.
        selected_norm = torch.linalg.vector_norm(output_cpu, dim=-1)
        mass_error = residual_mass * (max_v + selected_norm)

        contribution_logs: dict[int, torch.Tensor] = {}
        for pid in unseen:
            distance = self._value_distance_upper(
                output_cpu,
                self._summaries[pid],
            )
            log_distance = torch.where(
                distance > 0,
                torch.log(distance),
                torch.full_like(distance, -torch.inf),
            )
            contribution_logs[pid] = log_bounds[pid] + log_distance

        log_contribution = self._stack_logsumexp(
            list(contribution_logs.values()),
            qh,
        )
        # Overflow to +inf is conservative. A finite ceiling would turn a
        # large upper bound into an underestimate and could certify an error.
        value_error = torch.exp(log_contribution - log_z_selected)
        value_error = torch.where(
            torch.isneginf(log_contribution),
            torch.zeros_like(value_error),
            value_error,
        )
        return residual_mass, torch.minimum(mass_error, value_error), contribution_logs

    def attend_decode(
        self,
        query: torch.Tensor,
        current_keys: torch.Tensor,
        current_values: torch.Tensor,
        *,
        epsilon: float = 1e-3,
        max_history_pages: int | None = None,
        min_recent_pages: int = 0,
        scale: float | None = None,
    ) -> tuple[torch.Tensor, CertifiedDecodeReport]:
        """Certified one-token autoregressive attention.

        query:          [query_heads, key_dim]
        current_keys:   [kv_heads, key_dim]
        current_values: [kv_heads, value_dim]

        The current token is always included exactly. Historical pages are
        paged in only as needed for the requested per-head L2 error bound.
        """
        if query.ndim != 2:
            raise ValueError("query must have shape [query_heads, key_dim]")
        if current_keys.ndim != 2 or current_values.ndim != 2:
            raise ValueError(
                "current_keys/current_values must have shape [kv_heads, dim]"
            )
        if epsilon < 0:
            raise ValueError("epsilon must be non-negative")
        if max_history_pages is not None and max_history_pages < 0:
            raise ValueError("max_history_pages must be non-negative")
        if min_recent_pages < 0:
            raise ValueError("min_recent_pages must be non-negative")

        # Reuse base validation with a singleton token axis.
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
        if not math.isfinite(scale) or scale < 0:
            raise ValueError("certified attention requires a finite, non-negative scale")
        q = query.detach().to(self.resident_device).float()[:, None, :]
        query_cpu = query.detach().float().cpu()
        current_k = self._expand_kv_heads(
            ck.detach().to(self.resident_device),
            qh,
        )
        current_v = self._expand_kv_heads(
            cv.detach().to(self.resident_device),
            qh,
        )

        # Start from the always-present current-token partition.
        running_max, running_z, running_num = self._partition(
            q,
            current_k,
            current_v,
            scale=scale,
            mask=None,
        )
        # Drop singleton query-token dimension.
        running_max = running_max[:, 0]
        running_z = running_z[:, 0]
        running_num = running_num[:, 0, :]

        page_ids = sorted(self._pages)
        log_bounds = {
            pid: self._log_z_upper(
                query_cpu,
                self._summaries[pid],
                scale,
            )
            for pid in page_ids
        }

        start_faults = self._page_faults
        start_hits = self._cache_hits
        start_bytes = self._bytes_transferred

        active_list: list[int] = []
        active: set[int] = set()

        def add_page(pid: int) -> None:
            nonlocal running_max, running_z, running_num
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
            nm, nz, nn = self._combine(
                running_max,
                running_z,
                running_num,
                part_max[:, 0],
                part_z[:, 0],
                part_num[:, 0, :],
            )
            running_max, running_z, running_num = nm, nz, nn
            active_list.append(pid)
            active.add(pid)

        mandatory = (
            page_ids[-min(min_recent_pages, len(page_ids)) :]
            if min_recent_pages
            else []
        )
        for pid in mandatory:
            if (
                max_history_pages is not None
                and len(active) >= max_history_pages
            ):
                break
            add_page(pid)

        while True:
            log_z_selected = running_max.cpu() + torch.log(running_z.cpu())
            output = running_num / running_z[:, None]
            if not page_ids or len(active) == len(page_ids):
                residual = torch.zeros(qh)
                errors = torch.zeros(qh)
                contribution_logs: dict[int, torch.Tensor] = {}
            else:
                residual, errors, contribution_logs = self._certificate(
                    query_cpu=query_cpu,
                    output_cpu=output.detach().cpu(),
                    log_z_selected=log_z_selected,
                    active=active,
                    log_bounds=log_bounds,
                )

            if float(errors.max().item()) <= epsilon:
                break
            if len(active) == len(page_ids):
                break
            if (
                max_history_pages is not None
                and len(active) >= max_history_pages
            ):
                break

            unseen = [pid for pid in page_ids if pid not in active]
            next_pid = max(
                unseen,
                key=lambda pid: float(
                    contribution_logs[pid].max().item()
                ),
            )
            add_page(next_pid)

        output = running_num / running_z[:, None]
        max_error = float(errors.max().item())
        report = CertifiedDecodeReport(
            active_page_ids=tuple(active_list),
            logical_tokens_before=self.logical_tokens,
            max_head_error_upper_bound=max_error,
            head_error_upper_bounds=tuple(float(x) for x in errors.tolist()),
            head_mass_upper_bounds=tuple(float(x) for x in residual.tolist()),
            certified=max_error <= epsilon,
            epsilon=float(epsilon),
            page_faults=self._page_faults - start_faults,
            cache_hits=self._cache_hits - start_hits,
            bytes_transferred=self._bytes_transferred - start_bytes,
            resident_tokens=self.resident_tokens,
            peak_resident_tokens=self.peak_resident_tokens,
            all_history_touched=len(active) == len(page_ids),
        )
        return output, report

    def attend_decode_and_append(
        self,
        query: torch.Tensor,
        current_keys: torch.Tensor,
        current_values: torch.Tensor,
        **kwargs,
    ) -> tuple[torch.Tensor, CertifiedDecodeReport]:
        output, report = self.attend_decode(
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
