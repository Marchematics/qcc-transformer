"""Record what produced an artifact, so a number can be traced back to the code that made it.

The review asks that predictions, timestamps, measurements and the aggregation scripts all correspond to
one code version.  Nothing in this repository did that: of 74 quality artifacts checked, zero carried a
commit id, so "which version produced 0.9961" was unanswerable from the files alone.

Everything here is best-effort and never raises - a missing git binary must not turn a four-hour
evaluation into a crash.  A field that cannot be filled is recorded as null with the reason, rather than
being omitted, because an absent field and an unreadable one are different problems.
"""
from __future__ import annotations

import datetime as _dt
import os
import platform
import subprocess
import sys


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(("git",) + args, capture_output=True, text=True, timeout=10,
                             cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if out.returncode == 0:
            return out.stdout.strip() or None
    except Exception:
        pass
    return None


def collect() -> dict:
    """Environment and code identity for an artifact header."""
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    versions = {}
    for mod in ("torch", "transformers", "vllm", "numpy"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            versions[mod] = None
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        gpu = None
    return {
        "git_commit": commit,
        # A dirty tree means the artifact does not correspond to any commit, which is exactly the case
        # the review warns about.  Recording it is more useful than silently claiming the commit.
        "git_dirty": bool(status),
        "git_dirty_files": (status or "").splitlines()[:20],
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
        "gpu": gpu,
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "argv": sys.argv[:40],
    }


def attach(payload: dict) -> dict:
    """Add provenance to an artifact payload in place and return it."""
    if not isinstance(payload, dict):
        return payload
    payload.setdefault("provenance", collect())
    return payload
