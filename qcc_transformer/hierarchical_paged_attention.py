"""Hierarchical certified paging for sublinear summary discovery.

CertifiedPagedKVBank can avoid loading most cold KV pages, but its flat
certificate still scores every page summary per query. This module builds an
online binary summary forest. A query starts from O(log N) roots and refines
only ambiguous nodes. Every internal summary safely contains all descendant
keys and values, so the same attention-output certificate remains valid before
leaf pages are materialized.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .certified_paged_attention import (
    CertifiedDecodeReport,
    CertifiedPagedKVBank,
    HeadPageSummary,
)


@dataclass(frozen=True)
class SummaryTreeNode:
    level: int
    first_page: int
    last_page: int
    tokens: int
    key_center: torch.Tensor
    key_radius: torch.Tensor
    key_min: torch.Tensor
    key_max: torch.Tensor
    value_center: torch.Tensor
    value_radius: torch.Tensor
    max_value_norm: torch.Tensor
    left: "SummaryTreeNode | None" = None
    right: "SummaryTreeNode | None" = None
    page_id: int | None = None

    @property
    def is_leaf(self) -> bool:
        return self.page_id is not None


@dataclass(frozen=True)
class HierarchicalDecodeReport:
    base: CertifiedDecodeReport
    summary_roots: int
    summary_nodes_expanded: int
    summary_nodes_scored: int
    max_frontier_nodes: int

    @property
    def active_page_ids(self) -> tuple[int, ...]:
        return self.base.active_page_ids

    @property
    def certified(self) -> bool:
        return self.base.certified

    @property
    def max_head_error_upper_bound(self) -> float:
        return self.base.max_head_error_upper_bound

    @property
    def all_history_touched(self) -> bool:
        return self.base.all_history_touched


class HierarchicalCertifiedPagedKVBank(CertifiedPagedKVBank):
    """Lossless cold KV plus a dynamically maintained certified summary tree."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._roots: list[SummaryTreeNode] = []

    def clear(self) -> None:
        super().clear()
        self._roots.clear()

    @property
    def summary_roots(self) -> tuple[SummaryTreeNode, ...]:
        return tuple(self._roots)

    @staticmethod
    def _leaf(summary: HeadPageSummary) -> SummaryTreeNode:
        return SummaryTreeNode(
            level=0,
            first_page=summary.page_id,
            last_page=summary.page_id,
            tokens=summary.tokens,
            key_center=summary.key_center,
            key_radius=summary.key_radius,
            key_min=summary.key_min,
            key_max=summary.key_max,
            value_center=summary.value_center,
            value_radius=summary.value_radius,
            max_value_norm=summary.max_value_norm,
            page_id=summary.page_id,
        )

    @staticmethod
    def _merge(
        left: SummaryTreeNode,
        right: SummaryTreeNode,
    ) -> SummaryTreeNode:
        if left.level != right.level:
            raise ValueError("only equal-level summary nodes can be merged")
        if left.last_page + 1 != right.first_page:
            raise ValueError("summary nodes must be contiguous")

        total = left.tokens + right.tokens
        wl = left.tokens / total
        wr = right.tokens / total
        kc = left.key_center * wl + right.key_center * wr
        vc = left.value_center * wl + right.value_center * wr

        left_kr = (
            torch.linalg.vector_norm(left.key_center - kc, dim=-1)
            + left.key_radius
        )
        right_kr = (
            torch.linalg.vector_norm(right.key_center - kc, dim=-1)
            + right.key_radius
        )
        left_vr = (
            torch.linalg.vector_norm(left.value_center - vc, dim=-1)
            + left.value_radius
        )
        right_vr = (
            torch.linalg.vector_norm(right.value_center - vc, dim=-1)
            + right.value_radius
        )

        return SummaryTreeNode(
            level=left.level + 1,
            first_page=left.first_page,
            last_page=right.last_page,
            tokens=total,
            key_center=kc,
            key_radius=torch.maximum(left_kr, right_kr),
            key_min=torch.minimum(left.key_min, right.key_min),
            key_max=torch.maximum(left.key_max, right.key_max),
            value_center=vc,
            value_radius=torch.maximum(left_vr, right_vr),
            max_value_norm=torch.maximum(
                left.max_value_norm,
                right.max_value_norm,
            ),
            left=left,
            right=right,
        )

    def append(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[int, ...]:
        created = super().append(keys, values)
        for pid in created:
            node = self._leaf(self._summaries[pid])
            while self._roots and self._roots[-1].level == node.level:
                node = self._merge(self._roots.pop(), node)
            self._roots.append(node)
        return created

    def _node_log_z_upper(
        self,
        query_cpu: torch.Tensor,
        node: SummaryTreeNode,
        scale: float,
    ) -> torch.Tensor:
        qh = int(query_cpu.shape[0])
        center = self._repeat_head_summary(node.key_center, qh)
        radius = self._repeat_head_summary(node.key_radius, qh)
        kmin = self._repeat_head_summary(node.key_min, qh)
        kmax = self._repeat_head_summary(node.key_max, qh)
        qnorm = torch.linalg.vector_norm(query_cpu, dim=-1)
        ball = (query_cpu * center).sum(dim=-1) + qnorm * radius
        box = torch.where(
            query_cpu >= 0,
            query_cpu * kmax,
            query_cpu * kmin,
        ).sum(dim=-1)
        return math.log(node.tokens) + scale * torch.minimum(ball, box)

    def _node_value_distance_upper(
        self,
        output_cpu: torch.Tensor,
        node: SummaryTreeNode,
    ) -> torch.Tensor:
        qh = int(output_cpu.shape[0])
        center = self._repeat_head_summary(node.value_center, qh)
        radius = self._repeat_head_summary(node.value_radius, qh)
        return (
            torch.linalg.vector_norm(center - output_cpu, dim=-1)
            + radius
        )

    @staticmethod
    def _contains_active(
        node: SummaryTreeNode,
        active: set[int],
    ) -> bool:
        return any(
            node.first_page <= pid <= node.last_page
            for pid in active
        )

    def _frontier_without(
        self,
        active: set[int],
    ) -> list[SummaryTreeNode]:
        frontier: list[SummaryTreeNode] = []

        def visit(node: SummaryTreeNode) -> None:
            if not self._contains_active(node, active):
                frontier.append(node)
                return
            if node.is_leaf:
                return
            assert node.left is not None and node.right is not None
            visit(node.left)
            visit(node.right)

        for root in self._roots:
            visit(root)
        return frontier

    def _frontier_certificate(
        self,
        *,
        query_cpu: torch.Tensor,
        output_cpu: torch.Tensor,
        log_z_selected: torch.Tensor,
        frontier: list[SummaryTreeNode],
        scale: float,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        dict[int, tuple[torch.Tensor, torch.Tensor]],
    ]:
        qh = int(query_cpu.shape[0])
        if not frontier:
            zero = torch.zeros(qh)
            return zero, zero, {}

        per_node: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        log_z_bounds: list[torch.Tensor] = []
        contribution_logs: list[torch.Tensor] = []

        for node in frontier:
            log_z = self._node_log_z_upper(query_cpu, node, scale)
            distance = self._node_value_distance_upper(output_cpu, node)
            log_distance = torch.where(
                distance > 0,
                torch.log(distance),
                torch.full_like(distance, -torch.inf),
            )
            contribution = log_z + log_distance
            per_node[id(node)] = (log_z, contribution)
            log_z_bounds.append(log_z)
            contribution_logs.append(contribution)

        log_unseen_z = self._stack_logsumexp(log_z_bounds, qh)
        residual = torch.sigmoid(log_unseen_z - log_z_selected)

        assert self._max_value_norm_by_kv_head is not None
        max_v = self._repeat_head_summary(
            self._max_value_norm_by_kv_head,
            qh,
        )
        selected_norm = torch.linalg.vector_norm(output_cpu, dim=-1)
        mass_error = residual * (max_v + selected_norm)

        log_contribution = self._stack_logsumexp(contribution_logs, qh)
        # Preserve the upper bound when exponentiation overflows.
        value_error = torch.exp(log_contribution - log_z_selected)
        value_error = torch.where(
            torch.isneginf(log_contribution),
            torch.zeros_like(value_error),
            value_error,
        )
        return residual, torch.minimum(mass_error, value_error), per_node

    def attend_decode_hierarchical(
        self,
        query: torch.Tensor,
        current_keys: torch.Tensor,
        current_values: torch.Tensor,
        *,
        epsilon: float = 1e-3,
        max_history_pages: int | None = None,
        min_recent_pages: int = 0,
        scale: float | None = None,
    ) -> tuple[torch.Tensor, HierarchicalDecodeReport]:
        """Certified one-token decode with hierarchical summary discovery."""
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

        start_faults = self._page_faults
        start_hits = self._cache_hits
        start_bytes = self._bytes_transferred

        active_list: list[int] = []
        active: set[int] = set()

        def add_page(pid: int) -> None:
            nonlocal running_max, running_z, running_num
            if pid in active:
                return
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
            active.add(pid)
            active_list.append(pid)

        page_ids = sorted(self._pages)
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

        frontier = self._frontier_without(active)
        roots = len(self._roots)
        expanded = 0
        scored = 0
        max_frontier = len(frontier)

        while True:
            log_z_selected = running_max.cpu() + torch.log(running_z.cpu())
            output = running_num / running_z[:, None]
            residual, errors, node_scores = self._frontier_certificate(
                query_cpu=query_cpu,
                output_cpu=output.detach().cpu(),
                log_z_selected=log_z_selected,
                frontier=frontier,
                scale=scale,
            )
            scored += len(frontier)
            max_frontier = max(max_frontier, len(frontier))

            if float(errors.max().item()) <= epsilon:
                break
            if not frontier:
                break
            if (
                max_history_pages is not None
                and len(active) >= max_history_pages
            ):
                break

            target = max(
                frontier,
                key=lambda node: float(
                    node_scores[id(node)][1].max().item()
                ),
            )
            frontier.remove(target)
            if target.is_leaf:
                assert target.page_id is not None
                add_page(target.page_id)
            else:
                assert target.left is not None and target.right is not None
                frontier.extend((target.left, target.right))
                expanded += 1

        output = running_num / running_z[:, None]
        max_error = float(errors.max().item())
        base = CertifiedDecodeReport(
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
        return output, HierarchicalDecodeReport(
            base=base,
            summary_roots=roots,
            summary_nodes_expanded=expanded,
            summary_nodes_scored=scored,
            max_frontier_nodes=max_frontier,
        )

    def attend_decode_and_append_hierarchical(
        self,
        query: torch.Tensor,
        current_keys: torch.Tensor,
        current_values: torch.Tensor,
        **kwargs,
    ) -> tuple[torch.Tensor, HierarchicalDecodeReport]:
        output, report = self.attend_decode_hierarchical(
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
