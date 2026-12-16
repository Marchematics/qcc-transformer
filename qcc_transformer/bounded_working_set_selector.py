"""Metadata-only bounded working-set selector.

This module provides a local single-attention condition only. It does not claim
LM-level generation guarantees.

The selector uses query-independent page metadata and never reads unselected
KV pages while making the decision.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class PageMeta:
    page_id: int
    mu: torch.Tensor
    radius: float
    n: int
    value_bound: float


@dataclass(frozen=True)
class SelectionResult:
    selected_pages: tuple[int, ...]
    fallback: bool
    reason: str | None
    omitted_mass_upper_bound: float
    output_error_upper_bound: float


def page_logit_upper(query: torch.Tensor, page: PageMeta, scale: float) -> float:
    q = query.float()
    return float(scale * (
        torch.dot(q, page.mu.float()).item()
        + torch.linalg.vector_norm(q).item() * page.radius
    ))


def page_logit_lower(query: torch.Tensor, page: PageMeta, scale: float) -> float:
    q = query.float()
    return float(scale * (
        torch.dot(q, page.mu.float()).item()
        - torch.linalg.vector_norm(q).item() * page.radius
    ))


def _logsumexp(xs):
    if not xs:
        return -math.inf
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def select_pages(query, pages, selected, *, scale, epsilon, budget_pages):
    """Select pages using conservative bounds.

    Selected pages use a lower partition bound. Omitted pages use an upper
    partition bound. This avoids treating an upper estimate of the selected
    denominator as evidence that omitted mass is small.
    """
    chosen = list(selected)
    page_map = {p.page_id: p for p in pages}

    while True:
        selected_pages = [page_map[i] for i in chosen]
        omitted = [p for p in pages if p.page_id not in chosen]

        log_z_selected = _logsumexp([
            page_logit_lower(query, p, scale) + math.log(max(1, p.n))
            for p in selected_pages
        ])
        log_z_omitted = _logsumexp([
            page_logit_upper(query, p, scale) + math.log(max(1, p.n))
            for p in omitted
        ])

        if log_z_omitted == -math.inf:
            mass = 0.0
        else:
            delta = log_z_omitted - log_z_selected
            mass = 1.0 if delta >= 0 else math.exp(delta) / (1.0 + math.exp(delta))
            if delta >= 0:
                mass = 1.0 / (1.0 + math.exp(-min(delta, 700.0)))

        max_value = max((p.value_bound for p in pages), default=0.0)
        error = 2.0 * max_value * mass

        if error <= epsilon:
            return SelectionResult(tuple(chosen), False, None, mass, error)

        if len(chosen) >= budget_pages or not omitted:
            return SelectionResult(
                tuple(chosen),
                True,
                "BUDGET_INSUFFICIENT_FOR_METADATA_BOUND",
                mass,
                error,
            )

        chosen.append(max(omitted, key=lambda p: page_logit_upper(query, p, scale)).page_id)
