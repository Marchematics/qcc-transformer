"""How many KV blocks one request occupies, from the engine's own geometry.

Device-memory deltas do not work for this: vLLM sizes the whole KV pool once, from
gpu_memory_utilization, so admitting a request changes `torch.cuda.memory_allocated()` by zero - measured
0.0 MiB and is therefore useless as a signal (verified).  The quantity that decides capacity is the
request's block count times the per-block size, and both come from the engine's own configuration:

    blocks_per_request = ceil(retained_slots / block_size)
    bytes_per_block    = block_size * layers * kv_heads * head_dim * 2 * element_bytes

For Full-KV, `retained_slots` is the prompt length.  For QCC it is the compiled working set, which is why
the two arms differ at all: the pool is the same size in both cases.
"""
from __future__ import annotations


def bytes_per_block(block_size: int, num_layers: int, num_kv_heads: int, head_dim: int,
                    element_bytes: int = 2) -> int:
    """K and V for one block, across every layer."""
    if min(block_size, num_layers, num_kv_heads, head_dim, element_bytes) <= 0:
        raise ValueError("geometry values must be positive")
    return block_size * num_layers * num_kv_heads * head_dim * 2 * element_bytes


def request_geometry(llm, prompt_tokens: int, retained_slots: int | None = None) -> dict:
    """Block count and bytes for one request, from the engine's configuration.

    ``retained_slots=None`` means Full-KV: the request keeps its whole prompt.
    """
    cfg = llm.llm_engine.model_config
    hf = cfg.hf_config
    block_size = int(getattr(cfg, "block_size", 16) or 16)
    layers = int(getattr(hf, "num_hidden_layers", 0))
    kv_heads = int(getattr(hf, "num_key_value_heads", None) or hf.num_attention_heads)
    head_dim = int(getattr(hf, "head_dim", None) or hf.hidden_size // hf.num_attention_heads)
    slots = prompt_tokens if retained_slots is None else int(retained_slots)
    blocks = (slots + block_size - 1) // block_size
    bpb = bytes_per_block(block_size, layers, kv_heads, head_dim)
    return {
        "prompt_tokens": int(prompt_tokens),
        "retained_slots": int(slots),
        "block_size": block_size,
        "blocks": int(blocks),
        "bytes_per_block": int(bpb),
        "request_kv_bytes": int(blocks * bpb),
    }
