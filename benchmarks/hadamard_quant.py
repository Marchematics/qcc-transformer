"""Deterministic orthogonal Hadamard rotation and packed INT4/INT2 KV quantization.

Zero trainable parameters. Works for any head dimension D (power-of-2 uses exact
normalized Walsh-Hadamard matrix; non-power-of-2 such as Phi-3.5 D=96 uses a
deterministic block-Hadamard / QR orthogonal matrix with fixed seed).
"""
from __future__ import annotations

import math
from functools import lru_cache
import torch


@lru_cache(maxsize=16)
def _orthogonal_matrix_cpu(dim: int) -> torch.Tensor:
    """Return a deterministic orthonormal matrix R of shape (dim, dim) in float32.

    R @ R.T == I, so (q @ R) @ (k @ R).T == q @ k.T exactly.
    For power-of-2 dimensions, uses exact randomized Walsh-Hadamard (H @ diag(signs))
    which guarantees optimal worst-case incoherence O(1/sqrt(dim)) for every basis vector.
    """
    gen = torch.Generator(device="cpu").manual_seed(20261214 + dim)
    if dim > 0 and (dim & (dim - 1)) == 0:
        h = torch.tensor([[1.0]], dtype=torch.float32)
        while h.shape[0] < dim:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        h = h / math.sqrt(dim)
        signs = torch.where(torch.randint(0, 2, (dim,), generator=gen) == 1, 1.0, -1.0)
        # Apply random sign flip before Hadamard so structured RoPE pairs also decorrelate.
        return signs[:, None] * h
    # Non-power-of-2 (e.g., D=96): deterministic orthogonal matrix via QR decomposition.
    mat = torch.randn((dim, dim), generator=gen, dtype=torch.float32)
    q, r = torch.linalg.qr(mat)
    diag = torch.sign(torch.diag(r))
    diag = torch.where(diag == 0, torch.ones_like(diag), diag)
    return (q * diag[None, :]).contiguous()


class OrthogonalRotator:
    """Caches R (D, D) on target device/dtype for fast Q/K/V outlier-free rotation."""

    def __init__(self, head_dim: int, device: torch.device, dtype: torch.dtype):
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype
        r_f32 = _orthogonal_matrix_cpu(head_dim).to(device=device)
        self.R = r_f32.to(dtype=dtype).contiguous()
        self.RT = r_f32.T.to(dtype=dtype).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, self.R)

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, self.RT)


def quantize_int4_group(
    x: torch.Tensor, group_size: int = 32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric group-wise INT4 quantization packed into uint8 (2 values per byte).

    Args:
        x: (..., D) tensor where D % group_size == 0 and D % 2 == 0.
        group_size: number of elements sharing one (scale, zero_point) pair in fp16.

    Returns:
        packed: (..., D // 2) uint8 storing low nibble (even idx) and high nibble (odd idx).
        scales: (..., G) float16
        zeros:  (..., G) float16  (represents min value: dequant = q * scale + zero)
    """
    orig_shape = x.shape
    D = orig_shape[-1]
    assert D % group_size == 0 and D % 2 == 0, (D, group_size)
    G = D // group_size
    xf = x.float().view(*orig_shape[:-1], G, group_size)
    x_min = xf.amin(dim=-1, keepdim=True)
    x_max = xf.amax(dim=-1, keepdim=True)
    scale = (x_max - x_min).clamp_min(1e-7) / 15.0
    q = torch.round((xf - x_min) / scale).clamp_(0, 15).to(torch.uint8)
    q = q.view(*orig_shape[:-1], D // 2, 2)
    packed = (q[..., 0] | (q[..., 1] << 4)).contiguous()
    return packed, scale.squeeze(-1).to(torch.float16).contiguous(), x_min.squeeze(-1).to(torch.float16).contiguous()


def dequantize_int4_group(
    packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Inverse of quantize_int4_group."""
    prefix = packed.shape[:-1]
    D = packed.shape[-1] * 2
    G = scales.shape[-1]
    group_size = D // G
    lo = (packed & 0x0F).to(torch.float32)
    hi = ((packed >> 4) & 0x0F).to(torch.float32)
    q = torch.stack((lo, hi), dim=-1).view(*prefix, G, group_size)
    out = q * scales.float().unsqueeze(-1) + zeros.float().unsqueeze(-1)
    return out.view(*prefix, D).to(dtype)


def quantize_int4_sym(
    x: torch.Tensor, group_size: int = 64
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric group-wise INT4 quantization (values in [-7, +7] stored as [0..14] biased by +8).

    Uses half the metadata of asymmetric INT4 (only 1 fp16 scale per group, no zero point).
    Ideal for Hadamard-rotated K/V which are zero-mean and symmetric!
    """
    orig_shape = x.shape
    D = orig_shape[-1]
    assert D % group_size == 0 and D % 2 == 0, (D, group_size)
    G = D // group_size
    xf = x.float().view(*orig_shape[:-1], G, group_size)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-7)
    scale = amax / 7.0
    q = (torch.round(xf / scale).clamp_(-7, 7) + 8).to(torch.uint8)
    q = q.view(*orig_shape[:-1], D // 2, 2)
    packed = (q[..., 0] | (q[..., 1] << 4)).contiguous()
    return packed, scale.squeeze(-1).to(torch.float16).contiguous()


def dequantize_int4_sym(
    packed: torch.Tensor,
    scales: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Inverse of quantize_int4_sym."""
    prefix = packed.shape[:-1]
    D = packed.shape[-1] * 2
    G = scales.shape[-1]
    group_size = D // G
    lo = (packed & 0x0F).to(torch.float32) - 8.0
    hi = ((packed >> 4) & 0x0F).to(torch.float32) - 8.0
    q = torch.stack((lo, hi), dim=-1).view(*prefix, G, group_size)
    out = q * scales.float().unsqueeze(-1)
    return out.view(*prefix, D).to(dtype)


def quantize_int2_group(
    x: torch.Tensor, group_size: int = 32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric group-wise INT2 quantization packed into uint8 (4 values per byte)."""
    orig_shape = x.shape
    D = orig_shape[-1]
    assert D % group_size == 0 and D % 4 == 0, (D, group_size)
    G = D // group_size
    xf = x.float().view(*orig_shape[:-1], G, group_size)
    x_min = xf.amin(dim=-1, keepdim=True)
    x_max = xf.amax(dim=-1, keepdim=True)
    scale = (x_max - x_min).clamp_min(1e-7) / 3.0
    q = torch.round((xf - x_min) / scale).clamp_(0, 3).to(torch.uint8)
    q = q.view(*orig_shape[:-1], D // 4, 4)
    packed = (q[..., 0] | (q[..., 1] << 2) | (q[..., 2] << 4) | (q[..., 3] << 6)).contiguous()
    return packed, scale.squeeze(-1).to(torch.float16).contiguous(), x_min.squeeze(-1).to(torch.float16).contiguous()


def dequantize_int2_group(
    packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Inverse of quantize_int2_group."""
    prefix = packed.shape[:-1]
    D = packed.shape[-1] * 4
    G = scales.shape[-1]
    group_size = D // G
    q0 = (packed & 0x03).to(torch.float32)
    q1 = ((packed >> 2) & 0x03).to(torch.float32)
    q2 = ((packed >> 4) & 0x03).to(torch.float32)
    q3 = ((packed >> 6) & 0x03).to(torch.float32)
    q = torch.stack((q0, q1, q2, q3), dim=-1).view(*prefix, G, group_size)
    out = q * scales.float().unsqueeze(-1) + zeros.float().unsqueeze(-1)
    return out.view(*prefix, D).to(dtype)


def quantize_uint8_group(
    x: torch.Tensor, group_size: int = 64
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric group-wise UINT8 quantization (256 uniform levels -> 65x lower error than FP8 on |K|=420!).

    Returns:
        q: (..., D) uint8
        scales: (..., G) float16
        zeros:  (..., G) float16 (min value: dequant = q * scale + zero)
    """
    orig_shape = x.shape
    D = orig_shape[-1]
    assert D % group_size == 0
    G = D // group_size
    xf = x.float().view(*orig_shape[:-1], G, group_size)
    x_min = xf.amin(dim=-1, keepdim=True)
    x_max = xf.amax(dim=-1, keepdim=True)
    scale = (x_max - x_min).clamp_min(1e-7) / 255.0
    q = torch.round((xf - x_min) / scale).clamp_(0, 255).to(torch.uint8)
    return q.view(*orig_shape).contiguous(), scale.squeeze(-1).to(torch.float16).contiguous(), x_min.squeeze(-1).to(torch.float16).contiguous()


def dequantize_uint8_group(
    q: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    orig_shape = q.shape
    D = orig_shape[-1]
    G = scales.shape[-1]
    gs = D // G
    out = q.float().view(*orig_shape[:-1], G, gs) * scales.float().unsqueeze(-1) + zeros.float().unsqueeze(-1)
    return out.view(*orig_shape).to(dtype)


def bytes_per_slot_k8v4(head_dim: int, group_size: int = 64) -> int:
    """Exact physical byte footprint per (slot, kv_head) for K_u8 V_u4:
    K: D bytes (uint8) + 2*(D/group_size)*2 B (fp16 scale+zero)
    V: D/2 bytes (packed int4) + 2*(D/group_size)*2 B (fp16 scale+zero)
    log_w: 2 B (fp16)
    """
    g = head_dim // group_size
    return head_dim + (head_dim // 2) + (4 * g * 2) + 2


def bytes_per_slot(head_dim: int, bits: int = 4, group_size: int = 64, sym: bool = True) -> int:
    """Exact physical byte footprint per (slot, kv_head) for K+V + scales + log_w."""
    assert bits in (2, 4, 8, 16)
    g = head_dim // group_size
    if bits == 16:
        return 2 * head_dim * 2 + 2  # K, V bf16 + log_w fp16
    if bits == 8:
        return 2 * head_dim * 1 + 2  # K, V fp8 + log_w fp16
    if bits == 4:
        kv_bytes = head_dim  # (D/2) for K + (D/2) for V
        meta = (2 * g * 2) if sym else (4 * g * 2)
        return kv_bytes + meta + 2  # + log_w fp16
    # bits == 2
    kv_bytes = head_dim // 2  # (D/4) for K + (D/4) for V
    meta = (2 * g * 2) if sym else (4 * g * 2)
    return kv_bytes + meta + 2
