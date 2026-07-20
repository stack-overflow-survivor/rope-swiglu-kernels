"""Benchmark the fused kernels against their naive multi-op PyTorch
equivalents.

Usage:
    python benchmarks/bench.py
"""

import os
import sys
import time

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
)


def bench(fn, *args, warmup=5, iters=50, **kwargs):
    for _ in range(warmup):
        fn(*args, **kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn(*args, **kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1000.0  # ms


def bench_rope(device, dtype):
    batch, heads, seq_len, head_dim = 4, 32, 2048, 128
    Q = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=dtype)
    K = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=dtype)
    cos, sin = build_rope_cache(seq_len, head_dim, device=device, dtype=dtype)

    def kernel_call():
        return apply_rope_qk(Q, K, cos, sin)

    def ref_call():
        return _reference_apply_rope(Q, cos, sin, None), _reference_apply_rope(K, cos, sin, None)

    t_kernel = bench(kernel_call)
    t_ref = bench(ref_call)
    print(f"RoPE      (B={batch},H={heads},S={seq_len},D={head_dim}): "
          f"kernel={t_kernel:.3f}ms  reference={t_ref:.3f}ms  speedup={t_ref / t_kernel:.2f}x")


def bench_rmsnorm(device, dtype):
    num_rows, hidden_dim = 8192, 4096
    x = torch.randn(num_rows, hidden_dim, device=device, dtype=dtype)
    weight = torch.randn(hidden_dim, device=device, dtype=dtype)

    t_kernel = bench(rmsnorm, x, weight)
    t_ref = bench(_reference_rmsnorm, x, weight, 1e-6)
    print(f"RMSNorm   (rows={num_rows},dim={hidden_dim}): "
          f"kernel={t_kernel:.3f}ms  reference={t_ref:.3f}ms  speedup={t_ref / t_kernel:.2f}x")


def bench_swiglu(device, dtype):
    num_rows, intermediate_dim = 8192, 11008  # LLaMA-7B MLP intermediate size
    gate = torch.randn(num_rows, intermediate_dim, device=device, dtype=dtype)
    up = torch.randn(num_rows, intermediate_dim, device=device, dtype=dtype)

    t_kernel = bench(swiglu, gate, up)
    t_ref = bench(_reference_swiglu, gate, up)
    print(f"SwiGLU    (rows={num_rows},dim={intermediate_dim}): "
          f"kernel={t_kernel:.3f}ms  reference={t_ref:.3f}ms  speedup={t_ref / t_kernel:.2f}x")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    print(f"device={device}")
    if device == "cpu":
        print("(no CUDA device -- benchmarking the reference implementation against itself, "
              "so speedup will be ~1.0x. Run on a CUDA machine with the extension built to see "
              "the real kernel-vs-reference comparison.)")

    bench_rope(device, dtype)
    bench_rmsnorm(device, dtype)
    bench_swiglu(device, dtype)
