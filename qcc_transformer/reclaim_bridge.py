"""Carry "this request's KV is compacted, free its tail" from the worker to the scheduler.

The block-reclaim path has one structural obstacle: the KV compaction must run in the worker (it touches
the GPU cache), while the block table and the allocator live in the EngineCore process.  `_RECLAIM` is a
module-level dict, so the worker's list of compacted requests is invisible to the scheduler and the free
never happens - the compaction computes the right block count and then nothing returns the memory.

vLLM already has a per-step worker->scheduler channel: `ModelRunnerOutput`, a dataclass the worker fills
and the scheduler consumes.  Adding one field to it is a far smaller change than a new IPC path, and it
is the channel the scheduler already trusts for request identity.

This module owns the field, the writer (worker side) and the reader (scheduler side), so the two halves
cannot drift.  Everything is opt-in through QCC_RECLAIM=1 and degrades to a no-op when the vLLM in use
has a different `ModelRunnerOutput` shape - in which case `supported()` says so rather than silently
dropping the signal, because a reclaim that quietly does nothing is exactly the failure this whole audit
exists to prevent.
"""
from __future__ import annotations

import os

_FIELD = "qcc_compacted"
_installed: dict[str, bool] = {}


def supported() -> tuple[bool, str]:
    """Whether this vLLM's ModelRunnerOutput can carry the signal."""
    try:
        from vllm.v1.outputs import ModelRunnerOutput
    except Exception as exc:  # pragma: no cover - version dependent
        return False, f"no vllm.v1.outputs.ModelRunnerOutput: {exc}"
    import dataclasses
    if not dataclasses.is_dataclass(ModelRunnerOutput):
        return False, "ModelRunnerOutput is not a dataclass, so a field cannot be added"
    names = {f.name for f in dataclasses.fields(ModelRunnerOutput)}
    if _FIELD in names:
        return True, "field already present"
    return True, "field can be added"


def install() -> bool:
    """Opt-in only.  Patches ModelRunnerOutput, which is known to perturb vLLM's executor.

    Default is the side channel: it needs no change to vLLM, and it is honest about being in-process
    only.  Set QCC_RECLAIM_BRIDGE=model_runner_output to force the patching path.
    """
    if os.environ.get("QCC_RECLAIM_BRIDGE", "side_channel") != "model_runner_output":
        _installed.pop(_FIELD, None)
        return False
    """Add the field to ModelRunnerOutput. Idempotent; returns False when unsupported.

    A dataclass's fields are fixed at class-creation time: `setattr(cls, name, field(...))` does not
    register a field, it just stores the `Field` object as a class attribute, so every instance would
    return that object instead of an empty dict - reproduced.  The class is therefore rebuilt with the
    extra field and swapped into the module, keeping the original name so imports elsewhere still bind
    to it.
    """
    if _installed.get(_FIELD):
        return True
    ok, _why = supported()
    if not ok:
        return False
    import dataclasses
    import vllm.v1.outputs as outputs_mod
    Original = outputs_mod.ModelRunnerOutput
    names = {f.name for f in dataclasses.fields(Original)}
    if _FIELD in names:
        _installed[_FIELD] = True
        return True
    # req_id -> live slot count, meaning "the first ceil(live/block) blocks hold everything decode
    # will read; the rest can go back to the pool".
    # Rebuild every original field, including the ones with no default - dropping those silently
    # removed `req_ids` and `req_id_to_index` from the constructor, which broke every caller.
    specs = []
    for f in dataclasses.fields(Original):
        if f.default is not dataclasses.MISSING:
            specs.append((f.name, f.type, dataclasses.field(default=f.default)))
        elif f.default_factory is not dataclasses.MISSING:
            specs.append((f.name, f.type, dataclasses.field(default_factory=f.default_factory)))
        else:
            specs.append((f.name, f.type))
    specs.append((_FIELD, dict, dataclasses.field(default_factory=dict)))
    Rebuilt = dataclasses.make_dataclass(Original.__name__, specs)
    Rebuilt.__module__ = Original.__module__
    Rebuilt.__qualname__ = Original.__qualname__

    # Keep the subclass relationship.  vLLM's executor asserts on the type of what `execute_model`
    # returns, and a wholesale replacement of the dataclass perturbs the module's identity in a way
    # that surfaced as `assert isinstance(output, IntermediateTensors)` failing inside the engine -
    # observed when this bridge was installed and gone when QCC_RECLAIM was unset.
    #
    # Subclassing the original instead of replacing it keeps every existing isinstance check valid:
    # old code that refers to the original class still matches, because the new class IS one.
    class _WithReclaim(Original):  # type: ignore[misc, valid-type]
        pass

    for f in dataclasses.fields(Rebuilt):
        if f.name == _FIELD:
            continue
        setattr(_WithReclaim, f.name, f)
    _WithReclaim.__annotations__ = dict(getattr(Original, "__annotations__", {}))
    _WithReclaim.__annotations__[_FIELD] = dict
    _WithReclaim.__module__ = Original.__module__
    _WithReclaim.__qualname__ = Original.__qualname__
    _WithReclaim.__name__ = Original.__name__

    # `publish`/`consume` read and write the field through getattr/setattr, so no dataclass machinery is
    # needed at runtime; the default lives on the class.
    _WithReclaim.qcc_compacted = {}
    outputs_mod.ModelRunnerOutput = _WithReclaim
    _installed[_FIELD] = True
    return True


def _unwrap(output: object) -> object:
    """Peel vLLM's async wrapper down to the object that crosses to the scheduler.

    `sample_tokens` returns `AsyncModelRunnerOutput`, not `ModelRunnerOutput` - traced as
    `[qcc-pub] sample_tokens -> AsyncOutput`.  Setting the field on the wrapper put it on an object the
    scheduler never sees, so the signal vanished with no error; `get_output()` is the accessor that
    yields the real one.
    """
    if hasattr(output, "get_output") and not hasattr(output, "req_ids"):
        try:
            return output.get_output()
        except Exception:
            return output
    return output


def publish(output: object, pending: dict) -> None:
    """Worker side: attach the compacted-request map to this step's output instance.

    Sets the attribute on the *instance*, not the class.  The class-level route (rebuilding the
    dataclass) broke vLLM's executor with `assert isinstance(output, IntermediateTensors)` - the engine
    is sensitive to that swap.  An instance attribute rides the same pickle to the scheduler process
    without touching any type, which is what the cross-process case needs.
    """
    if os.environ.get("QCC_RECLAIM") != "1" or not pending:
        return
    target = _unwrap(output)
    if os.environ.get("QCC_TRACE"):
        print(f"[qcc-pub-target] original={type(output).__name__} "
              f"target={type(target).__name__} same={target is output} "
              f"has_field={hasattr(target, _FIELD)}", flush=True)
    try:
        setattr(target, _FIELD, dict(pending))
    except Exception as exc:
        if os.environ.get("QCC_TRACE"):
            print(f"[qcc-pub-target] setattr failed: {type(exc).__name__}: {exc}", flush=True)


def consume(output: object) -> dict:
    """Scheduler side: read the map, defaulting to empty when the field is absent."""
    if os.environ.get("QCC_RECLAIM") != "1":
        return {}
    return getattr(output, _FIELD, None) or {}


# --------------------------------------------------------------------------- #
# Side-channel, used when patching ModelRunnerOutput is not safe
# --------------------------------------------------------------------------- #

#: Fallback channel: req_id -> live slots, written by the worker and read by the scheduler when both
#: run in one process.  This exists because rebuilding vLLM's ModelRunnerOutput dataclass broke an
#: executor type assertion (`assert isinstance(output, IntermediateTensors)`) even when the rebuilt
#: class carried the right name - the engine's own type plumbing is sensitive to the swap in a way
#: that is not worth chasing when a dict does the job.
#:
#: The dict is only visible in-process.  Under vLLM's default multi-process deployment the worker and
#: the EngineCore are different processes, so this path silently does nothing - which is why
#: `channel()` reports which one is in use rather than leaving the caller to assume.
_SIDE: dict[str, int] = {}


def channel() -> str:
    """Which transport is live: 'model_runner_output', 'side_channel', or 'none'."""
    if _installed.get(_FIELD):
        return "model_runner_output"
    if os.environ.get("QCC_RECLAIM") == "1":
        return "side_channel"
    return "none"


def publish_side(pending: dict) -> None:
    """Worker side of the fallback channel."""
    if os.environ.get("QCC_RECLAIM") != "1" or not pending:
        return
    _SIDE.update(pending)


def consume_side() -> dict:
    """Scheduler side of the fallback channel; clears what it hands out."""
    if os.environ.get("QCC_RECLAIM") != "1":
        return {}
    out = dict(_SIDE)
    _SIDE.clear()
    return out
