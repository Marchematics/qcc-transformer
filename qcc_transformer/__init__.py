"""QCC-Transformer research prototype.

The core package is importable with the mandatory Torch dependency alone.
Hugging Face/runtime integrations are exported when their optional dependency
is installed.
"""

from .associative import AssociativeLandmarkState, SetAssociativeLandmarkBank
from .causal_coreset import CausalWeightedKVBank, CausalWeightedKVState
from .hybrid_archive import (
    HybridQCCArchive,
    LandmarkAdmissionPredictor,
    enable_hybrid_retrofit,
    load_hybrid_retrofit_adapter,
    patch_hf_model_hybrid,
    upgrade_qcc_attention,
)
from .model import (
    QCCArchive,
    QCCForCausalLM,
    QCCSelfAttention,
    SinusoidalPositionEmbedding,
    count_archive_elements,
)
from .paged_attention import PagedAttentionReport, PagedKVBank, RoutedPageReport
from .certified_paged_attention import (
    CertifiedDecodeReport,
    CertifiedPagedKVBank,
    HeadPageSummary,
)
from .virtual_context import AttentionReport, PageSummary, VirtualContext
from .predictive_paged_attention import Proto2PagedKVBank
from .hierarchical_paged_attention import (
    HierarchicalCertifiedPagedKVBank,
    HierarchicalDecodeReport,
    SummaryTreeNode,
)
from .predictive_paged_attention import (
    PredictiveDecodeReport,
    PredictivePagedKVBank,
)
from .hf_paged import (
    HFLosslessPagedAttention,
    HFPagedStats,
    SharedPageRouteState,
    decode_paged,
    paged_hf_stats,
    patch_llama_style_model_paged,
    reset_hf_paged_cache,
    stream_prefill_paged,
)

__all__ = [
    "AssociativeLandmarkState",
    "SetAssociativeLandmarkBank",
    "CausalWeightedKVBank",
    "CausalWeightedKVState",
    "HybridQCCArchive",
    "LandmarkAdmissionPredictor",
    "enable_hybrid_retrofit",
    "load_hybrid_retrofit_adapter",
    "patch_hf_model_hybrid",
    "upgrade_qcc_attention",
    "QCCArchive",
    "QCCForCausalLM",
    "QCCSelfAttention",
    "SinusoidalPositionEmbedding",
    "count_archive_elements",
    "PagedAttentionReport",
    "PagedKVBank",
    "RoutedPageReport",
    "CertifiedDecodeReport",
    "CertifiedPagedKVBank",
    "HeadPageSummary",
    "AttentionReport",
    "PageSummary",
    "VirtualContext",
    "Proto2PagedKVBank",
    "HierarchicalCertifiedPagedKVBank",
    "HierarchicalDecodeReport",
    "SummaryTreeNode",
    "PredictiveDecodeReport",
    "PredictivePagedKVBank",
    "HFLosslessPagedAttention",
    "HFPagedStats",
    "SharedPageRouteState",
    "decode_paged",
    "paged_hf_stats",
    "patch_llama_style_model_paged",
    "reset_hf_paged_cache",
    "stream_prefill_paged",
]

from .retrofit import (
    FidelityReport,
    HFQCCAttention,
    QCCCacheHandle,
    compare_logits,
    load_retrofit_adapter,
    patch_hf_model,
    reset_hf_qcc_cache,
    retrofit_adapter_state,
    save_retrofit_adapter,
)
from .hf_loading import load_hf_causal_lm, model_input_device

__all__ += [
    "HFQCCAttention",
    "FidelityReport",
    "QCCCacheHandle",
    "load_retrofit_adapter",
    "patch_hf_model",
    "retrofit_adapter_state",
    "save_retrofit_adapter",
    "compare_logits",
    "reset_hf_qcc_cache",
    "load_hf_causal_lm",
    "model_input_device",
]

try:
    from .retention import (
        RetentionConfig,
        compile_bounded_cache,
        fixed_rope_length,
        lexical_anchors,
        observation_scores,
        prune_cache,
        select_indices,
    )
except ModuleNotFoundError as exc:
    # transformers is optional in pyproject.toml. Pure-Torch memory primitives
    # must still import when the HF integration dependency is absent.
    if exc.name != "transformers" and not str(exc.name).startswith("transformers."):
        raise
else:
    __all__ += [
        "RetentionConfig",
        "compile_bounded_cache",
        "fixed_rope_length",
        "lexical_anchors",
        "observation_scores",
        "prune_cache",
        "select_indices",
    ]

from .vllm import QCCVLLMBackend, QCCVLLMState
from .vllm_hybrid import HybridQCCVLLMBackend, HybridQCCVLLMState
from .vllm_plugin import register_vllm_backend

__all__ += [
    "QCCVLLMState",
    "QCCVLLMBackend",
    "HybridQCCVLLMState",
    "HybridQCCVLLMBackend",
    "register_vllm_backend",
]
