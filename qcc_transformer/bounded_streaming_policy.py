"""Bounded working-set policy for QCC extension experiments.

This is a policy layer between metadata selection and physical attention.
It does not claim a language-model guarantee. It returns one of:

1. SELECT: metadata bound is sufficient under the requested budget.
2. FALLBACK_EXACT: budget is insufficient and caller must run exact streaming.

The caller must account exact-streaming cost when FALLBACK_EXACT is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import torch

from .bounded_working_set_selector import PageMeta, SelectionResult, select_pages


class WorkingSetDecision(str, Enum):
    SELECT = "select"
    FALLBACK_EXACT = "fallback_exact"


@dataclass(frozen=True)
class WorkingSetPlan:
    decision: WorkingSetDecision
    selected_pages: tuple[int, ...]
    bound_error: float
    omitted_mass_upper_bound: float
    reason: str | None



def plan_working_set(
    query: torch.Tensor,
    pages: list[PageMeta],
    *,
    scale: float,
    epsilon: float,
    budget_pages: int,
    initial_pages: list[int] | None = None,
) -> WorkingSetPlan:
    """Produce a bounded resident plan without reading KV pages.

    If the metadata condition cannot be satisfied within the hard budget,
    this function explicitly requests exact streaming. It never enlarges the
    budget silently.
    """
    result: SelectionResult = select_pages(
        query,
        pages,
        initial_pages or [],
        scale=scale,
        epsilon=epsilon,
        budget_pages=budget_pages,
    )
    if result.fallback:
        return WorkingSetPlan(
            decision=WorkingSetDecision.FALLBACK_EXACT,
            selected_pages=result.selected_pages,
            bound_error=result.output_error_upper_bound,
            omitted_mass_upper_bound=result.omitted_mass_upper_bound,
            reason=result.reason,
        )
    return WorkingSetPlan(
        decision=WorkingSetDecision.SELECT,
        selected_pages=result.selected_pages,
        bound_error=result.output_error_upper_bound,
        omitted_mass_upper_bound=result.omitted_mass_upper_bound,
        reason=None,
    )
