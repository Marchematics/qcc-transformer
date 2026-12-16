"""Query-independent joint K/V metadata bounds for local attention.

This module only targets a single attention layer. It does not imply LM-level
NLL or generation guarantees.

The exact decomposition is:

    o - o_S = (N_R - Z_R o_S) / (Z_S + Z_R)

where R is omitted history and S is selected history. Bounding only N_R is
invalid because the renormalization term Z_R o_S remains.

This implementation keeps conservative metadata-only bounds. It deliberately
falls back when the bound is not useful.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral

import torch


@dataclass(frozen=True)
class JointPageMeta:
    page_id: int
    key_center: torch.Tensor
    key_radius: float
    value_center: torch.Tensor
    value_radius: float
    token_count: int


@dataclass(frozen=True)
class JointBound:
    selected_logz_lower: float
    omitted_logz_upper: float
    omitted_mass_upper: float
    output_error_upper: float


def _lse(xs):
    if not xs:
        return -math.inf
    return float(torch.logsumexp(torch.tensor(xs, dtype=torch.float64), dim=0))


def _key_upper(query, page, scale):
    if scale == 0:
        return 0.0
    q = query.detach().to(device="cpu", dtype=torch.float64)
    center = page.key_center.detach().to(device="cpu", dtype=torch.float64)
    return scale * (torch.dot(q, center).item() + torch.linalg.vector_norm(q).item() * page.key_radius)


def _key_lower(query, page, scale):
    if scale == 0:
        return 0.0
    q = query.detach().to(device="cpu", dtype=torch.float64)
    center = page.key_center.detach().to(device="cpu", dtype=torch.float64)
    return scale * (torch.dot(q, center).item() - torch.linalg.vector_norm(q).item() * page.key_radius)


def _value_envelope(page):
    center = page.value_center.detach().to(device="cpu", dtype=torch.float64)
    return math.hypot(*center.tolist()) + page.value_radius


def _positive_exp_upper(exponent):
    # An omitted mass/error must not become an exact zero by underflow. Round
    # the final exponential upward, retaining infinity on overflow.
    try:
        value = math.exp(exponent)
    except OverflowError:
        return math.inf
    return math.nextafter(value, math.inf)


def joint_output_bound(query, selected, omitted, *, scale):
    """Conservative local attention bound.

    Uses a lower bound for selected partition and upper bound for omitted
    partition. The value term is bounded by selected-output and omitted-value
    radius; it never assumes unweighted value cancellation.
    """
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("scale must be finite and non-negative")
    selected = list(selected)
    omitted = list(omitted)
    if query.ndim != 1 or not bool(torch.isfinite(query).all()):
        raise ValueError("query must be a finite vector")
    for page in selected + omitted:
        if not isinstance(page.token_count, Integral) or page.token_count <= 0:
            raise ValueError("token_count must be a positive integer")
        if any(not math.isfinite(r) or r < 0 for r in (page.key_radius, page.value_radius)):
            raise ValueError("metadata radii must be finite and non-negative")
        if page.key_center.shape != query.shape or page.value_center.ndim != 1:
            raise ValueError("metadata centers must be vectors with compatible key dimension")
        if not bool(torch.isfinite(page.key_center).all() and torch.isfinite(page.value_center).all()):
            raise ValueError("metadata centers must be finite")
    selected_terms = [math.log(max(p.token_count, 1)) + _key_lower(query, p, scale) for p in selected]
    omitted_terms = [math.log(max(p.token_count, 1)) + _key_upper(query, p, scale) for p in omitted]

    log_zs = _lse(selected_terms)
    log_zr = _lse(omitted_terms)
    if not math.isfinite(log_zs) or math.isnan(log_zr):
        return JointBound(log_zs, log_zr, 1.0, math.inf)

    if not omitted:
        return JointBound(log_zs, log_zr, 0.0, 0.0)

    # Keep the mass in log space through the error calculation. A tiny mass
    # may underflow on its own yet produce a representable error with large V.
    log_ratio = log_zr - log_zs
    log_mass = (-math.log1p(math.exp(-log_ratio)) if log_ratio >= 0
                else log_ratio - math.log1p(math.exp(log_ratio)))
    omitted_mass = min(1.0, _positive_exp_upper(log_mass))

    # o - o_S = omitted_mass * (o_R - o_S). Both convex combinations
    # need a norm envelope: omitted values may be zero while o_S is nonzero.
    omitted_value_bound = max(
        (_value_envelope(p) for p in omitted),
        default=0.0,
    )
    selected_value_bound = max(
        (_value_envelope(p) for p in selected),
        default=0.0,
    )
    value_envelope = selected_value_bound + omitted_value_bound
    if value_envelope == 0:
        error = 0.0
    elif math.isinf(value_envelope):
        error = math.inf
    else:
        error = _positive_exp_upper(math.log(value_envelope) + log_mass)
    return JointBound(log_zs, log_zr, omitted_mass, error)
