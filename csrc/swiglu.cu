// swiglu.cu
//
// SwiGLU activation, the gated MLP activation used in LLaMA/Mistral/Qwen
// -style feed-forward blocks:
//
//   swiglu(gate, up) = silu(gate) * up = (gate * sigmoid(gate)) * up
//
// gate and up are the outputs of two separate GEMMs (gate_proj, up_proj)
// applied to the same normalized input; this kernel fuses the activation
// step that runs on their outputs. Naive PyTorch is three ops (sigmoid,
// mul, mul) with two intermediate tensors; this is one pass, one kernel
// launch, one write.

#include <cuda_runtime.h>
#include <math.h>

namespace swiglu_kernels {

__global__ void swiglu_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    long n)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float g = gate[i];
    float silu_g = g / (1.f + expf(-g));
    out[i] = silu_g * up[i];
}

void launch_swiglu(
    const float* gate, const float* up, float* out,
    long n, cudaStream_t stream)
{
    int threads = 256;
    long blocks = (n + threads - 1) / threads;
    swiglu_kernel<<<blocks, threads, 0, stream>>>(gate, up, out, n);
}

} // namespace swiglu_kernels
