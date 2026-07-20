// rope.cu
//
// Rotary Positional Embeddings (RoPE), "rotate-half" convention -- the same
// formulation used by HF LLaMA/Mistral/Qwen-style models:
//
//   x1, x2 = split(x, 2, dim=-1)             # first half, second half
//   rotate_half(x) = concat(-x2, x1)
//   out = x * cos + rotate_half(x) * sin
//
// The naive PyTorch implementation of this is 4-5 separate ops (split,
// negate, concat, 2x mul, add) that each round-trip through global memory.
// This kernel does the whole thing in one pass per element, and the host
// wrapper below computes the cos/sin table once and reuses it for both Q
// and K, instead of the (common) mistake of recomputing per-call.

#include <cuda_runtime.h>
#include <math.h>

namespace rope_kernels {

// One block per (batch, head, seq_pos); threads stride over head_dim/2.
__global__ void rope_kernel(
    const float* __restrict__ x,          // [B, H, S, D]
    float* __restrict__ out,              // [B, H, S, D]
    const float* __restrict__ cos_table,  // [S, D/2] (or [max_pos, D/2] indexed via position_ids)
    const float* __restrict__ sin_table,  // [S, D/2]
    const long* __restrict__ position_ids, // [B, S], may be nullptr -> use sequence index directly
    int B, int H, int S, int D)
{
    int half_d = D / 2;
    long idx = blockIdx.x;
    int s = idx % S;
    int h = (idx / S) % H;
    int b = idx / ((long)S * H);
    if (b >= B) return;

    long pos = position_ids ? position_ids[(long)b * S + s] : (long)s;

    const float* x_row = x + (((long)b * H + h) * S + s) * D;
    float* out_row = out + (((long)b * H + h) * S + s) * D;
    const float* cos_row = cos_table + pos * half_d;
    const float* sin_row = sin_table + pos * half_d;

    for (int i = threadIdx.x; i < half_d; i += blockDim.x) {
        float x1 = x_row[i];
        float x2 = x_row[i + half_d];
        float c = cos_row[i];
        float sn = sin_row[i];
        out_row[i]          = x1 * c - x2 * sn;
        out_row[i + half_d] = x2 * c + x1 * sn;
    }
}

void launch_rope(
    const float* x, float* out,
    const float* cos_table, const float* sin_table,
    const long* position_ids,
    int B, int H, int S, int D,
    cudaStream_t stream)
{
    dim3 grid((long)B * H * S);
    dim3 block(min(D / 2, 256));
    rope_kernel<<<grid, block, 0, stream>>>(x, out, cos_table, sin_table, position_ids, B, H, S, D);
}

} // namespace rope_kernels
