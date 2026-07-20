"""Python-facing API for the RoPE / RMSNorm / SwiGLU CUDA kernels.

Falls back to pure-PyTorch reference implementations when the compiled
extension isn't available, so this package is importable (and testable) on
machines without a CUDA build toolchain -- same pattern used across the
other kernel repos in this series.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

try:
    import rope_swiglu_kernels_ext as _ext  # compiled CUDA extension
    _HAS_EXT = True
except ImportError:
    _ext = None
    _HAS_EXT = False


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------

def build_rope_cache(seq_len: int, head_dim: int, base: float = 10000.0, device=None, dtype=torch.float32):
    """Precompute the cos/sin table for RoPE, shape [seq_len, head_dim // 2].

    Cheap (O(seq_len * head_dim)) and only depends on shape/base, so it's
    computed once with ordinary PyTorch ops and reused across calls/layers
    -- there's no benefit to a custom kernel for this part.
    """
    half_dim = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half_dim, device=device, dtype=torch.float32) * 2 / head_dim))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)  # [seq_len, half_dim]
    return angles.cos().to(dtype), angles.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _reference_apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, position_ids: Optional[torch.Tensor]):
    # x: [B, H, S, D], cos/sin: [S_cache, D/2]
    if position_ids is None:
        cos_sel, sin_sel = cos, sin
    else:
        cos_sel = cos[position_ids]  # [B, S, D/2]
        sin_sel = sin[position_ids]
    cos_full = torch.cat([cos_sel, cos_sel], dim=-1)
    sin_full = torch.cat([sin_sel, sin_sel], dim=-1)
    if position_ids is None:
        cos_full = cos_full[None, None, :, :]
        sin_full = sin_full[None, None, :, :]
    else:
        cos_full = cos_full[:, None, :, :]
        sin_full = sin_full[:, None, :, :]
    return x * cos_full + _rotate_half(x) * sin_full


def apply_rope_qk(
    Q: torch.Tensor,
    K: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: Optional[torch.Tensor] = None,
    force_reference: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary positional embeddings to Q and K.

    Q, K: [batch, heads, seq_len, head_dim].
    cos, sin: [cache_len, head_dim // 2], from build_rope_cache().
    position_ids: optional [batch, seq_len] int tensor for KV-cache offsets
      (e.g. decoding step N attends with position N, not 0). If None,
      positions 0..seq_len-1 are used directly.
    """
    use_ext = _HAS_EXT and Q.is_cuda and not force_reference
    if use_ext:
        return tuple(_ext.apply_rope_qk(Q, K, cos, sin, position_ids))

    return (
        _reference_apply_rope(Q, cos, sin, position_ids),
        _reference_apply_rope(K, cos, sin, position_ids),
    )


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------

def _reference_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x_normed = x * torch.rsqrt(variance + eps)
    return x_normed * weight


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, force_reference: bool = False) -> torch.Tensor:
    """RMSNorm: x / sqrt(mean(x^2) + eps) * weight, normalizing over the last dim."""
    use_ext = _HAS_EXT and x.is_cuda and not force_reference
    if use_ext:
        return _ext.rmsnorm_forward(x, weight, eps)
    return _reference_rmsnorm(x, weight, eps)


# ---------------------------------------------------------------------------
# SwiGLU
# ---------------------------------------------------------------------------

def _reference_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(gate) * up


def swiglu(gate: torch.Tensor, up: torch.Tensor, force_reference: bool = False) -> torch.Tensor:
    """swiglu(gate, up) = silu(gate) * up."""
    use_ext = _HAS_EXT and gate.is_cuda and not force_reference
    if use_ext:
        return _ext.swiglu_forward(gate, up)
    return _reference_swiglu(gate, up)


__all__ = ["build_rope_cache", "apply_rope_qk", "rmsnorm", "swiglu"]
