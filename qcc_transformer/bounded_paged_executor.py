"""Execution layer for metadata-bounded QCC paging.

This module connects selection decisions to execution semantics. It does not
claim LM-level guarantees. Selection is layer-local attention only. If a bound
cannot be met under the hard budget, callers must choose exact streaming or
explicit failure.
"""

from __future__ import annotations

from dataclasses import dataclass

from .bounded_working_set_selector import SelectionResult


@dataclass(frozen=True)
class ExecutionDecision:
    mode: str
    selected_pages: tuple[int, ...]
    fallback_reason: str | None


def decide_execution(selection: SelectionResult) -> ExecutionDecision:
    """Translate selector output into an explicit execution mode.

    No hidden budget increase is allowed here. A fallback decision means the
    selected subset cannot be used as a certified approximation for the local
    attention condition.
    """
    if selection.fallback:
        return ExecutionDecision(
            mode="FALLBACK_EXACT_STREAM",
            selected_pages=selection.selected_pages,
            fallback_reason=selection.reason,
        )
    return ExecutionDecision(
        mode="SELECTED_EXACT_ATTENTION",
        selected_pages=selection.selected_pages,
        fallback_reason=None,
    )
