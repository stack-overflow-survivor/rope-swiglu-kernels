"""Correctness tests for RoPE / RMSNorm / SwiGLU.

Reference-implementation tests run on CPU with no CUDA required. The CUDA
kernel tests are skipped automatically when no GPU / compiled extension is
present, matching the pattern used across the other kernel repos in this
series.
"""

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from rope_swiglu_kernels import (
    apply_rope_qk,
    build_rope_cache,
    rmsnorm,
    swiglu,
    _reference_apply_rope,
    _reference_rmsnorm,
    _reference_swiglu,
    _rotate_half,
)


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------

def test_rotate_half_matches_manual_split():
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    # head_dim=4 -> x1=[1,2], x2=[3,4] -> rotate_half = [-3,-4,1,2]
    expected = torch.tensor([[-3.0, -4.0, 1.0, 2.0]])
    torch.testing.assert_close(_rotate_half(x), expected)


def test_rope_identity_at_zero_frequency_component():
    """The highest-index frequency pair (i = half_dim-1) for base=10000 and
    large head_dim rotates very slowly; at position 0 ALL frequencies give
    angle=0, so RoPE at position 0 must be the identity transform."""
    torch.manual_seed(0)
    batch, heads, seq_len, head_dim = 1, 1, 1, 8
    x = torch.randn(batch, heads, seq_len, head_dim)
    cos, sin = build_rope_cache(seq_len, head_dim)

    out = _reference_apply_rope(x, cos, sin, position_ids=None)
    torch.testing.assert_close(out, x, atol=1e-5, rtol=1e-5)


def test_rope_preserves_vector_norm():
    """RoPE is a rotation (orthogonal transform applied per 2D pair), so it
    must preserve the L2 norm of each (x1_i, x2_i) pair, and therefore the
    overall vector norm."""
    torch.manual_seed(1)
    batch, heads, seq_len, head_dim = 2, 3, 16, 32
    x = torch.randn(batch, heads, seq_len, head_dim)
    cos, sin = build_rope_cache(seq_len, head_dim)

    out = _reference_apply_rope(x, cos, sin, position_ids=None)
    norm_in = x.norm(dim=-1)
    norm_out = out.norm(dim=-1)
    torch.testing.assert_close(norm_in, norm_out, atol=1e-4, rtol=1e-4)


def test_rope_position_ids_offset_matches_manual_indexing():
    """Using position_ids=[5,6,7,...] should give the same result as slicing
    the cache starting from position 5 -- this is the KV-cache-offset case
    used during autoregressive decoding."""
    torch.manual_seed(2)
    batch, heads, seq_len, head_dim = 1, 2, 4, 16
    cache_len = 20
    offset = 5

    x = torch.randn(batch, heads, seq_len, head_dim)
    cos, sin = build_rope_cache(cache_len, head_dim)

    position_ids = torch.arange(offset, offset + seq_len)[None, :].expand(batch, seq_len)
    out_via_ids = _reference_apply_rope(x, cos, sin, position_ids)

    cos_sliced = cos[offset:offset + seq_len]
    sin_sliced = sin[offset:offset + seq_len]
    out_via_slice = _reference_apply_rope(x, cos_sliced, sin_sliced, position_ids=None)

    torch.testing.assert_close(out_via_ids, out_via_slice, atol=1e-5, rtol=1e-5)


def test_apply_rope_qk_cpu_fallback_runs():
    torch.manual_seed(3)
    batch, heads, seq_len, head_dim = 1, 2, 8, 16
    Q = torch.randn(batch, heads, seq_len, head_dim)
    K = torch.randn(batch, heads, seq_len, head_dim)
    cos, sin = build_rope_cache(seq_len, head_dim)

    Q_out, K_out = apply_rope_qk(Q, K, cos, sin)
    assert Q_out.shape == Q.shape
    assert K_out.shape == K.shape


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------

def test_rmsnorm_matches_manual_formula():
    torch.manual_seed(4)
    x = torch.randn(4, 16)
    weight = torch.randn(16)
    eps = 1e-6

    out = _reference_rmsnorm(x, weight, eps)

    manual = torch.empty_like(x)
    for row in range(x.shape[0]):
        rms = math.sqrt((x[row] ** 2).mean().item() + eps)
        manual[row] = x[row] / rms * weight

    torch.testing.assert_close(out, manual, atol=1e-5, rtol=1e-5)


def test_rmsnorm_unit_weight_scales_to_unit_rms():
    torch.manual_seed(5)
    x = torch.randn(8, 64) * 5.0  # arbitrary scale
    weight = torch.ones(64)

    out = rmsnorm(x, weight, eps=1e-8)
    rms_out = out.pow(2).mean(dim=-1).sqrt()
    torch.testing.assert_close(rms_out, torch.ones(8), atol=1e-3, rtol=1e-3)


# ---------------------------------------------------------------------------
# SwiGLU
# ---------------------------------------------------------------------------

def test_swiglu_matches_manual_silu_mul():
    torch.manual_seed(6)
    gate = torch.randn(4, 32)
    up = torch.randn(4, 32)

    out = swiglu(gate, up)
    manual = (gate * torch.sigmoid(gate)) * up
    torch.testing.assert_close(out, manual, atol=1e-5, rtol=1e-5)


def test_swiglu_zero_gate_gives_zero_output():
    gate = torch.zeros(4, 8)
    up = torch.randn(4, 8)
    out = swiglu(gate, up)
    torch.testing.assert_close(out, torch.zeros_like(out))


# ---------------------------------------------------------------------------
# CUDA kernel tests (skipped without a GPU + compiled extension)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU + compiled extension")
def test_cuda_rope_matches_reference():
    torch.manual_seed(7)
    device = "cuda"
    batch, heads, seq_len, head_dim = 2, 4, 128, 64
    Q = torch.randn(batch, heads, seq_len, head_dim, device=device)
    K = torch.randn(batch, heads, seq_len, head_dim, device=device)
    cos, sin = build_rope_cache(seq_len, head_dim, device=device)

    Q_kernel, K_kernel = apply_rope_qk(Q, K, cos, sin)
    Q_ref = _reference_apply_rope(Q, cos, sin, None)
    K_ref = _reference_apply_rope(K, cos, sin, None)

    torch.testing.assert_close(Q_kernel, Q_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(K_kernel, K_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU + compiled extension")
def test_cuda_rmsnorm_matches_reference():
    torch.manual_seed(8)
    device = "cuda"
    x = torch.randn(64, 4096, device=device)
    weight = torch.randn(4096, device=device)

    out_kernel = rmsnorm(x, weight, eps=1e-6)
    out_ref = _reference_rmsnorm(x, weight, eps=1e-6)
    torch.testing.assert_close(out_kernel, out_ref, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU + compiled extension")
def test_cuda_swiglu_matches_reference():
    torch.manual_seed(9)
    device = "cuda"
    gate = torch.randn(64, 11008, device=device)
    up = torch.randn(64, 11008, device=device)

    out_kernel = swiglu(gate, up)
    out_ref = _reference_swiglu(gate, up)
    torch.testing.assert_close(out_kernel, out_ref, atol=1e-4, rtol=1e-4)
