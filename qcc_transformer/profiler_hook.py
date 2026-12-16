"""Profiler adapter for existing HFLosslessPagedAttention state.

Only records values exposed by the runtime. Unknown backend timings remain
None. Streaming prefill marks its phase explicitly, including one-token tail
chunks; other calls use their input token count. No timing is inferred.
"""

from __future__ import annotations

from .hf_paged import iter_hf_paged_attention
from .runtime_profiler import QCCRuntimeEvent


def attach_qcc_profiler(model, profiler, request_id="request"):
    handles = []

    def hook(module, inputs, kwargs, _outputs):
        report = module.last_report
        if report is None:
            return
        stats = module.stats()
        hidden_states = inputs[0] if inputs else kwargs.get("hidden_states")
        token_count = int(hidden_states.shape[1])
        is_prefill = getattr(module, "_qcc_prefill_active", False) or token_count > 1
        stage = "prefill" if is_prefill else "decode"

        policy = "exact_decode"
        if is_prefill:
            policy = "exact_prefill"
        elif getattr(module, "decode_score_mode", None) is not None:
            policy = "predictive"
        elif getattr(module, "decode_epsilon", None) is not None:
            policy = "certificate"

        profiler.record(QCCRuntimeEvent(
            stage=stage,
            request_id=request_id,
            context_length=stats.logical_tokens,
            generated_tokens=0,
            layer_id=stats.layer_idx,
            policy=policy,
            score_mode=None if is_prefill else getattr(module, "decode_score_mode", None),
            total_pages=getattr(module.bank, "page_count", 0),
            selected_pages=stats.last_pages_touched,
            summary_nodes_scored=getattr(report, "summary_nodes_scored", None),
            summary_nodes_expanded=getattr(report, "summary_nodes_expanded", None),
            resident_tokens=stats.resident_tokens,
            peak_resident_tokens=stats.peak_resident_tokens,
            page_faults=getattr(report, "page_faults", None),
            cold_bytes_read=getattr(report, "bytes_transferred", None),
            summary_ms=None,
            transfer_ms=None,
            attention_ms=None,
            total_ms=None,
            certified=stats.last_certified,
            error_bound=stats.last_error_bound,
        ))

    for module in iter_hf_paged_attention(model):
        handles.append(module.register_forward_hook(hook, with_kwargs=True))
    return handles


def remove_qcc_profiler(handles):
    for handle in handles:
        handle.remove()
