"""Hugging Face bridge for exact cold-paged Llama-style attention.

The first integration target is exact streaming prefill, not generation API
compatibility.  A model is fed bounded token chunks with absolute positions;
each attention layer keeps its own lossless CPU/cold PagedKVBank and streams
historical pages through a bounded resident cache.  Outside attention, the
native decoder layer is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from .paged_attention import PagedAttentionReport, PagedKVBank, RoutedPageReport
from .certified_paged_attention import CertifiedDecodeReport
from .predictive_paged_attention import (
    PredictiveDecodeReport,
    PredictivePagedKVBank,
    Proto2PagedKVBank,
)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Current Llama/Qwen text RoPE tables are [batch, tokens, head_dim].
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (
        query * cos + _rotate_half(query) * sin,
        key * cos + _rotate_half(key) * sin,
    )


@dataclass
class SharedPageRouteState:
    """One physical-page route produced once and consumed by later layers."""

    router_layer: int
    first_consumer_layer: int
    page_ids: tuple[int, ...] | None = None
    router_invocations: int = 0

    def clear(self) -> None:
        self.page_ids = None


@dataclass(frozen=True)
class HFPagedStats:
    layer_idx: int
    logical_tokens: int
    resident_tokens: int
    peak_resident_tokens: int
    last_pages_touched: int
    last_certified: bool | None
    last_error_bound: float | None


class HFLosslessPagedAttention(nn.Module):
    """Drop-in Llama-style attention for batch-1 exact streaming prefill."""

    def __init__(
        self,
        base_attention: nn.Module,
        *,
        num_heads: int,
        num_key_value_heads: int,
        page_size: int = 128,
        resident_token_budget: int = 4096,
        cold_device: str | torch.device = "cpu",
        resident_device: str | torch.device | None = None,
        decode_epsilon: float | None = None,
        decode_max_history_pages: int | None = None,
        decode_min_recent_pages: int = 0,
        decode_score_mode: str | None = None,
        decode_budget_fraction: float | None = None,
        decode_budget_pages: int | None = None,
        shared_route_state: SharedPageRouteState | None = None,
        shared_route_role: str | None = None,
    ) -> None:
        super().__init__()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            if not hasattr(base_attention, name):
                raise TypeError(
                    f"attention module is missing required projection {name}"
                )
        if num_heads <= 0 or num_key_value_heads <= 0:
            raise ValueError("head counts must be positive")
        if num_heads % num_key_value_heads:
            raise ValueError(
                "num_heads must be divisible by num_key_value_heads"
            )

        self.base_attention = base_attention
        self.num_heads = int(num_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.head_dim = int(
            getattr(
                base_attention,
                "head_dim",
                base_attention.q_proj.out_features // num_heads,
            )
        )
        self.scaling = float(
            getattr(base_attention, "scaling", self.head_dim**-0.5)
        )
        self.layer_idx = int(getattr(base_attention, "layer_idx", -1))
        if resident_device is None:
            resident_device = base_attention.q_proj.weight.device

        if decode_epsilon is not None and decode_epsilon < 0:
            raise ValueError("decode_epsilon must be non-negative")
        if decode_budget_fraction is not None and decode_budget_pages is not None:
            raise ValueError(
                "provide at most one of decode_budget_fraction and decode_budget_pages"
            )
        self.decode_epsilon = decode_epsilon
        self.decode_max_history_pages = decode_max_history_pages
        self.decode_min_recent_pages = int(decode_min_recent_pages)
        self.decode_score_mode = decode_score_mode
        self.decode_budget_fraction = decode_budget_fraction
        self.decode_budget_pages = decode_budget_pages
        self.shared_route_state = shared_route_state
        self.shared_route_role = shared_route_role
        self.shared_route_enabled = True
        if self.shared_route_role not in (None, "router", "consumer"):
            raise ValueError(
                "shared_route_role must be None, 'router', or 'consumer'"
            )
        if self.shared_route_role is not None and self.shared_route_state is None:
            raise ValueError(
                "shared_route_role requires shared_route_state"
            )
        if (
            self.decode_score_mode is not None
            and self.decode_epsilon is not None
        ):
            raise ValueError(
                "predictive decode and certified decode are separate fast paths; "
                "configure decode_score_mode or decode_epsilon, not both"
            )
        if self.shared_route_role == "consumer":
            bank_cls = PagedKVBank
        elif self.decode_score_mode == "proto2" and self.decode_epsilon is None:
            bank_cls = Proto2PagedKVBank
        else:
            bank_cls = PredictivePagedKVBank
        self.bank = bank_cls(
            page_size=page_size,
            resident_token_budget=resident_token_budget,
            cold_device=cold_device,
            resident_device=resident_device,
        )
        self.last_report: (
            PagedAttentionReport
            | RoutedPageReport
            | CertifiedDecodeReport
            | PredictiveDecodeReport
            | None
        ) = None
        self._qcc_paged_attention = True

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            base = self.__dict__.get("_modules", {}).get("base_attention")
            if base is not None and hasattr(base, name):
                return getattr(base, name)
            raise

    def reset(self) -> None:
        self.bank.clear()
        self.last_report = None
        if self.shared_route_state is not None:
            self.shared_route_state.clear()

    def stats(self) -> HFPagedStats:
        report = self.last_report
        if report is None:
            pages = 0
            certified = None
            error = None
        elif isinstance(report, CertifiedDecodeReport):
            pages = len(report.active_page_ids)
            certified = report.certified
            error = report.max_head_error_upper_bound
        elif isinstance(report, (PredictiveDecodeReport, RoutedPageReport)):
            pages = len(report.active_page_ids)
            certified = None
            error = None
        else:
            pages = report.pages_touched
            certified = None
            error = None
        return HFPagedStats(
            layer_idx=self.layer_idx,
            logical_tokens=self.bank.logical_tokens,
            resident_tokens=self.bank.resident_tokens,
            peak_resident_tokens=self.bank.peak_resident_tokens,
            last_pages_touched=pages,
            last_certified=certified,
            last_error_bound=error,
        )

    def _project(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, tokens, _ = hidden_states.shape
        if batch != 1:
            raise NotImplementedError(
                "the first lossless paged HF bridge supports batch size 1"
            )
        q = self.base_attention.q_proj(hidden_states).view(
            batch,
            tokens,
            self.num_heads,
            self.head_dim,
        )
        k = self.base_attention.k_proj(hidden_states).view(
            batch,
            tokens,
            self.num_key_value_heads,
            self.head_dim,
        )
        v = self.base_attention.v_proj(hidden_states).view(
            batch,
            tokens,
            self.num_key_value_heads,
            self.head_dim,
        )

        q_norm = getattr(self.base_attention, "q_norm", None)
        k_norm = getattr(self.base_attention, "k_norm", None)
        v_norm = getattr(self.base_attention, "v_norm", None)
        if q_norm is not None:
            q = q_norm(q)
        if k_norm is not None:
            k = k_norm(k)
        if v_norm is not None:
            v = v_norm(v)

        return (
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
        )

    def _validate_attention_mask(
        self,
        mask: torch.Tensor | None,
        tokens: int,
    ) -> None:
        """Accept only masks already implemented by the paged causal kernel."""
        if mask is None:
            return
        history = self.bank.logical_tokens
        lengths = {tokens, history + tokens}
        if mask.ndim == 2:
            if (
                mask.shape[0] == 1
                and mask.shape[1] in lengths
                and bool(torch.all(mask == 1))
            ):
                return
            raise ValueError("paged attention supports only unpadded causal masks")
        if (
            mask.ndim != 4
            or mask.shape[0] != 1
            or mask.shape[1] not in (1, self.num_heads)
            or mask.shape[2] != tokens
            or mask.shape[3] not in lengths
        ):
            raise ValueError("paged attention requires a standard causal attention mask")

        key_tokens = int(mask.shape[-1])
        offset = 0 if key_tokens == tokens else history
        rows = torch.arange(tokens, device=mask.device)[:, None] + offset
        columns = torch.arange(key_tokens, device=mask.device)[None, :]
        expected = (columns <= rows)[None, None].expand_as(mask)
        if mask.dtype == torch.bool:
            allowed = mask
            valid = True
        elif mask.is_floating_point():
            allowed = mask == 0
            blocked = torch.isneginf(mask) | (mask == torch.finfo(mask.dtype).min)
            valid = bool(torch.all(allowed | blocked))
        else:
            valid = False
            allowed = mask == 0
        if not valid or not torch.equal(allowed, expected):
            raise ValueError(
                "paged attention supports only unpadded causal masks; "
                "padding, sliding-window, and attention bias masks require explicit support"
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, None]:
        if past_key_values is not None or kwargs.get("past_key_value") is not None:
            raise ValueError(
                "paged attention owns its KV history; call the model with use_cache=False "
                "and no external past_key_values"
            )
        if position_embeddings is None:
            raise ValueError(
                "HFLosslessPagedAttention requires model-supplied "
                "position_embeddings"
            )
        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape [batch, tokens, hidden]"
            )

        tokens = int(hidden_states.shape[1])
        if tokens == 0:
            raise ValueError("hidden_states must contain at least one token")
        position_ids = kwargs.get("position_ids")
        if position_ids is not None:
            expected_positions = torch.arange(
                self.bank.logical_tokens,
                self.bank.logical_tokens + tokens,
                device=position_ids.device,
                dtype=position_ids.dtype,
            ).unsqueeze(0)
            if not torch.equal(position_ids, expected_positions):
                raise ValueError(
                    "position_ids must continue the paged history at its logical length; "
                    "use decode_paged for a decode step"
                )
        self._validate_attention_mask(attention_mask, tokens)

        q, k, v = self._project(hidden_states)
        cos, sin = position_embeddings
        q, k = _apply_rope(q, k, cos, sin)

        batch, tokens, _ = hidden_states.shape
        if (
            tokens == 1
            and self.shared_route_enabled
            and self.shared_route_role == "consumer"
        ):
            assert self.shared_route_state is not None
            if self.shared_route_state.page_ids is None:
                raise RuntimeError(
                    "shared-route consumer executed before its router layer"
                )
            head_one, report = self.bank.attend_decode_pages_and_append(
                q[0, :, 0, :],
                k[0, :, 0, :],
                v[0, :, 0, :],
                self.shared_route_state.page_ids,
                scale=self.scaling,
            )
            head_out = head_one[:, None, :]
        elif tokens == 1 and self.decode_score_mode is not None:
            head_one, report = self.bank.attend_decode_predictive_and_append(
                q[0, :, 0, :],
                k[0, :, 0, :],
                v[0, :, 0, :],
                score_mode=self.decode_score_mode,
                budget_fraction=self.decode_budget_fraction,
                budget_pages=self.decode_budget_pages,
                min_recent_pages=self.decode_min_recent_pages,
                scale=self.scaling,
            )
            if (
                self.shared_route_enabled
                and self.shared_route_role == "router"
            ):
                assert self.shared_route_state is not None
                self.shared_route_state.page_ids = report.active_page_ids
                self.shared_route_state.router_invocations += 1
            head_out = head_one[:, None, :]
        elif tokens == 1 and self.decode_epsilon is not None:
            head_one, report = self.bank.attend_decode_and_append(
                q[0, :, 0, :],
                k[0, :, 0, :],
                v[0, :, 0, :],
                epsilon=self.decode_epsilon,
                max_history_pages=self.decode_max_history_pages,
                min_recent_pages=self.decode_min_recent_pages,
                scale=self.scaling,
            )
            head_out = head_one[:, None, :]
        else:
            head_out, report = self.bank.attend_and_append(
                q[0],
                k[0],
                v[0],
                scale=self.scaling,
            )
        self.last_report = report

        output = (
            head_out.transpose(0, 1)
            .reshape(batch, tokens, self.num_heads * self.head_dim)
            .to(hidden_states.dtype)
        )
        output = self.base_attention.o_proj(output)
        return output, None


def iter_hf_paged_attention(model: nn.Module):
    for module in model.modules():
        if isinstance(module, HFLosslessPagedAttention):
            yield module


def reset_hf_paged_cache(model: nn.Module) -> None:
    for attention in iter_hf_paged_attention(model):
        attention.reset()


def paged_hf_stats(model: nn.Module) -> list[HFPagedStats]:
    return [attention.stats() for attention in iter_hf_paged_attention(model)]


def patch_llama_style_model_paged(
    model: nn.Module,
    *,
    page_size: int = 128,
    resident_token_budget: int = 4096,
    cold_device: str | torch.device = "cpu",
    resident_device: str | torch.device | None = None,
    decode_epsilon: float | None = None,
    decode_max_history_pages: int | None = None,
    decode_min_recent_pages: int = 0,
    decode_score_mode: str | None = None,
    decode_budget_fraction: float | None = None,
    decode_budget_pages: int | None = None,
    decode_layer_profile: dict[int, dict[str, Any]] | None = None,
    decode_shared_router_layer: int | None = None,
    decode_shared_from_layer: int | None = None,
) -> nn.Module:
    """Replace decoder self-attention with exact lossless paged attention.

    The target must expose model.model.layers and config head counts, which
    covers modern Llama and Qwen2-style causal LMs.
    """
    backbone = getattr(model, "model", None)
    layers = getattr(backbone, "layers", None)
    config = getattr(model, "config", None)
    if layers is None or config is None:
        raise TypeError(
            "expected a Llama-style causal LM with model.layers and config"
        )

    num_heads = int(config.num_attention_heads)
    num_kv_heads = int(
        getattr(config, "num_key_value_heads", num_heads)
    )

    shared_state = None
    if decode_shared_router_layer is not None:
        router = int(decode_shared_router_layer)
        first_consumer = (
            router + 1
            if decode_shared_from_layer is None
            else int(decode_shared_from_layer)
        )
        if router < 0 or router >= len(layers):
            raise ValueError("decode_shared_router_layer is out of range")
        if first_consumer <= router or first_consumer > len(layers):
            raise ValueError(
                "decode_shared_from_layer must be after the router and "
                "no greater than the number of layers"
            )
        shared_state = SharedPageRouteState(
            router_layer=router,
            first_consumer_layer=first_consumer,
        )

    for position, layer in enumerate(layers):
        base = layer.self_attn
        if isinstance(base, HFLosslessPagedAttention):
            continue
        layer_idx = int(getattr(base, "layer_idx", position))
        spec = (
            (decode_layer_profile or {}).get(layer_idx, {})
        )
        layer_score_mode = spec.get("mode", decode_score_mode)
        layer_budget_fraction = spec.get(
            "budget_fraction",
            decode_budget_fraction,
        )
        layer_budget_pages = spec.get(
            "budget_pages",
            decode_budget_pages,
        )
        if "budget_pages" in spec and "budget_fraction" not in spec:
            layer_budget_fraction = None
        elif "budget_fraction" in spec and "budget_pages" not in spec:
            layer_budget_pages = None
        shared_role = None
        if shared_state is not None:
            if layer_idx == shared_state.router_layer:
                shared_role = "router"
                if layer_score_mode is None:
                    layer_score_mode = "proto2"
            elif layer_idx >= shared_state.first_consumer_layer:
                shared_role = "consumer"

        layer.self_attn = HFLosslessPagedAttention(
            base,
            num_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            page_size=page_size,
            resident_token_budget=resident_token_budget,
            cold_device=cold_device,
            resident_device=resident_device,
            decode_epsilon=decode_epsilon,
            decode_max_history_pages=decode_max_history_pages,
            decode_min_recent_pages=decode_min_recent_pages,
            decode_score_mode=layer_score_mode,
            decode_budget_fraction=layer_budget_fraction,
            decode_budget_pages=layer_budget_pages,
            shared_route_state=shared_state,
            shared_route_role=shared_role,
        )
    if shared_state is not None:
        model.qcc_shared_page_route = shared_state
    return model


@torch.no_grad()
def stream_prefill_paged(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    chunk_size: int,
    reset: bool = True,
    return_last_logits: bool = False,
) -> torch.Tensor:
    """Run exact chunked prefill through an internally paged model.

    Decode policies are temporarily disabled even when the last prefill chunk
    contains a single token. This preserves the invariant that prefill is exact
    and only post-prefill autoregressive steps may use selective paging.

    By default returns logits for every input token, retaining O(sequence *
    vocabulary) output memory. Set return_last_logits=True for generation:
    only the final [1, 1, vocabulary] logits are retained across chunks.
    use_cache=False prevents HF from constructing a second framework-owned
    Full-KV cache. Absolute position ids preserve RoPE phases across chunks.
    """
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("input_ids must have shape [1, sequence]")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if input_ids.shape[1] == 0:
        raise ValueError("input_ids must contain at least one token")
    attentions = list(iter_hf_paged_attention(model))
    if not attentions:
        raise ValueError("model has no paged attention; patch it before streaming prefill")
    if reset:
        reset_hf_paged_cache(model)
        position_offset = 0
    else:
        lengths = {attention.bank.logical_tokens for attention in attentions}
        if len(lengths) != 1:
            raise RuntimeError(
                "paged layers disagree on logical history length"
            )
        position_offset = lengths.pop() if lengths else 0
    decode_state = [
        (
            attention,
            attention.decode_epsilon,
            attention.decode_score_mode,
            attention.shared_route_enabled,
            getattr(attention, "_qcc_prefill_active", False),
        )
        for attention in attentions
    ]
    for attention, _, _, _, _ in decode_state:
        attention.decode_epsilon = None
        attention.decode_score_mode = None
        attention.shared_route_enabled = False
        attention._qcc_prefill_active = True

    total = int(input_ids.shape[1])
    outputs: list[torch.Tensor] = []
    try:
        for chunk_start in range(0, total, chunk_size):
            end = min(total, chunk_start + chunk_size)
            ids = input_ids[:, chunk_start:end]
            positions = torch.arange(
                position_offset + chunk_start,
                position_offset + end,
                device=input_ids.device,
                dtype=torch.long,
            ).unsqueeze(0)
            out = model(
                input_ids=ids,
                position_ids=positions,
                use_cache=False,
            )
            if return_last_logits:
                if end == total:
                    # Clone the slice so the returned tensor does not retain
                    # the full final chunk's underlying logits storage.
                    outputs.append(out.logits[:, -1:, :].clone())
            else:
                outputs.append(out.logits)
            del out
    finally:
        for attention, epsilon, score_mode, shared_enabled, prefill_active in decode_state:
            attention.decode_epsilon = epsilon
            attention.decode_score_mode = score_mode
            attention.shared_route_enabled = shared_enabled
            attention._qcc_prefill_active = prefill_active
    return outputs[0] if return_last_logits else torch.cat(outputs, dim=1)


@torch.no_grad()
def decode_paged(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Decode one token using the paged history's absolute position.

    Returns [1, 1, vocabulary] logits. The configured predictive or certified
    decode policy stays active. No Hugging Face cache is created.
    """
    if input_ids.ndim != 2 or tuple(input_ids.shape) != (1, 1):
        raise ValueError("decode input_ids must have shape [1, 1]")
    attentions = list(iter_hf_paged_attention(model))
    if not attentions:
        raise ValueError("model has no paged attention; patch it before decoding")
    lengths = {attention.bank.logical_tokens for attention in attentions}
    if len(lengths) != 1:
        raise RuntimeError("paged layers disagree on logical history length")
    position = lengths.pop()
    return model(
        input_ids=input_ids,
        position_ids=torch.tensor([[position]], device=input_ids.device),
        use_cache=False,
    ).logits
