# RoPE + Fused RMSNorm / SwiGLU Kernels

<p align="center">
  <img src="assets/architecture.svg" alt="Where RoPE, RMSNorm, and SwiGLU sit inside a LLaMA-style transformer block" width="900">
</p>

Three CUDA kernels covering the non-attention building blocks of a
LLaMA/Mistral/Qwen-style transformer layer: **rotary positional embeddings**
(RoPE), **RMSNorm**, and the **SwiGLU** gated activation. Companion project
to [long-context-attention-kernels](https://github.com/data-geek-astronomy/long-context-attention-kernels)
(the attention mechanism itself) and
[cuda-fusion-compiler](https://github.com/data-geek-astronomy/cuda-fusion-compiler)
(an automatic fusion pass for arbitrary elementwise op graphs) — this repo
is the hand-written fusion of three *specific*, ubiquitous op sequences that
show up in essentially every open-weight LLM released since LLaMA.

## The problem

None of these three ops are attention, but all three run on every token of
every layer, and the naive PyTorch version of each is several separate
kernel launches with materialized intermediates:

| Op | Naive PyTorch | This repo |
|---|---|---|
| RoPE | split, negate, concat, 2×mul, add (~5 ops, 2 extra tensors) | 1 kernel, no intermediates |
| RMSNorm | pow, mean, add, rsqrt, mul, mul (~6 ops) | 1 kernel (reduce + scale fused) |
| SwiGLU | sigmoid, mul, mul (~3 ops, 1 extra tensor) | 1 kernel |

None of these are compute-bound — they're all memory-bandwidth-bound
elementwise/reduction ops, so the win is entirely about cutting the number
of global-memory round trips, not FLOPs.

## What's inside

### 1. RoPE (`csrc/rope.cu`)
Rotate-half convention (the one HF Transformers uses for LLaMA/Mistral/
Qwen): `out = x * cos + rotate_half(x) * sin`. The kernel fuses the split,
negate, concat, and both multiply-adds into a single pass — each thread
handles one `(x1[i], x2[i])` pair and writes both outputs directly, so
`rotate_half(x)` is never materialized as its own tensor.

The Python-level `apply_rope_qk(Q, K, cos, sin)` call computes the cos/sin
table once (cheap, done in plain PyTorch — no kernel needed for that part)
and reuses it for both Q and K, rather than the common mistake of
recomputing trig per call. Supports `position_ids` for KV-cache-offset
decoding (position `N` during autoregressive generation, not `0`).

### 2. RMSNorm (`csrc/rmsnorm.cu`)
`x / sqrt(mean(x^2) + eps) * weight`, no mean-subtraction and no bias
(that's what makes it cheaper than LayerNorm). One block per row, a
shared-memory tree reduction for the mean-of-squares, then every thread
re-reads its slice of `x` from **registers-adjacent shared/global cache**
and writes the scaled output — one read, one write per element, one kernel
launch total.

### 3. SwiGLU (`csrc/swiglu.cu`)
`silu(gate) * up`, the gated activation used in place of plain GELU/ReLU
in LLaMA-family MLP blocks. Straight elementwise fusion of sigmoid + 2
multiplies into one grid-stride loop.

## Build

```bash
git clone <this repo>
cd rope-swiglu-kernels
pip install torch numpy pybind11
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
pip install ..
```

Or via `setup.py` directly: `pip install .` from the repo root. Requires
CUDA 11.0+.

## Usage

```python
import torch
from rope_swiglu_kernels import apply_rope_qk, build_rope_cache, rmsnorm, swiglu

batch, heads, seq_len, head_dim, hidden_dim, intermediate_dim = 2, 32, 2048, 128, 4096, 11008
device = "cuda"

# --- RoPE ---
Q = torch.randn(batch, heads, seq_len, head_dim, device=device)
K = torch.randn(batch, heads, seq_len, head_dim, device=device)
cos, sin = build_rope_cache(seq_len, head_dim, device=device)
Q, K = apply_rope_qk(Q, K, cos, sin)

# --- RMSNorm ---
x = torch.randn(batch * seq_len, hidden_dim, device=device)
weight = torch.ones(hidden_dim, device=device)
x = rmsnorm(x, weight, eps=1e-6)

# --- SwiGLU ---
gate = torch.randn(batch * seq_len, intermediate_dim, device=device)
up = torch.randn(batch * seq_len, intermediate_dim, device=device)
mlp_out = swiglu(gate, up)
```

Every function falls back to a pure-PyTorch reference implementation when
no CUDA device or compiled extension is available (`force_reference=True`
to opt into that path explicitly even on a GPU machine, e.g. for debugging
or A/B correctness checks).

## Testing

```bash
pip install pytest
pytest tests/
```

The reference-implementation tests (rotation preserves vector norm,
RoPE at position 0 is identity, RMSNorm scales to unit RMS, SwiGLU matches
manual `silu*mul`, etc.) run on CPU with no GPU required. The CUDA-kernel-
vs-reference comparison tests are automatically skipped without a GPU +
compiled extension.

## Benchmarking

```bash
python benchmarks/bench.py
```

Compares each kernel against its naive-PyTorch equivalent at realistic
LLaMA-ish shapes (seq_len=2048, hidden_dim=4096, intermediate_dim=11008).

## Status / roadmap

- [x] RoPE forward (rotate-half, fp32, position_ids support)
- [x] RMSNorm forward
- [x] SwiGLU forward
- [ ] fp16 / bf16 support (currently fp32 only, for simplicity)
- [ ] Backward passes (training support)
- [ ] GQA-aware RoPE (different head counts for Q vs K, already supported
      at the API level since Q and K are rotated independently — just needs
      a benchmark/test pass to confirm)

## License

MIT
