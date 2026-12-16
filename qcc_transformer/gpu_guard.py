"""Cap this process's share of a shared GPU.

The cards here are shared with another user's training runs.  A probe that grows
into all remaining free memory does not merely fail itself - it can starve an
allocation the other job is about to make, and that job has been running for
hours.  Being the process that causes someone else's OOM is worse than being slow.

`torch.cuda.set_per_process_memory_fraction` is a hard allocator ceiling: once
the process holds that share, further allocations raise instead of taking more
from the card.  It must be called before the first allocation, so callers
`guard_gpu(...)` before loading a model.

Opt-in through ``QCC_GPU_MEM_FRACTION``; when unset, behaviour is unchanged.
"""
from __future__ import annotations

import os


def guard_gpu(fraction: float | None = None, *, verbose: bool = True) -> float | None:
    """Limit this process to ``fraction`` of each visible device's memory.

    Returns the fraction applied, or ``None`` when no limit was set.  A no-op
    without CUDA, so CPU-only runs and tests are unaffected.
    """
    if fraction is None:
        env = os.environ.get("QCC_GPU_MEM_FRACTION")
        if not env:
            return None
        try:
            fraction = float(env)
        except ValueError:
            raise ValueError(f"QCC_GPU_MEM_FRACTION must be a float, got {env!r}") from None
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")

    try:
        import torch
    except ImportError:                      # pragma: no cover - torch is required anyway
        return None
    if not torch.cuda.is_available():
        return None

    torch.cuda.set_per_process_memory_fraction(fraction)
    if verbose:
        n = torch.cuda.device_count()
        free = []
        for i in range(n):
            try:
                f, total = torch.cuda.mem_get_info(i)
                free.append(round(f / 2**20))
            except Exception:                # pragma: no cover
                free.append(None)
        print(f"  [gpu_guard] capped to {fraction:.0%} of each device; "
              f"free MiB per device at start: {free}", flush=True)
    return fraction
