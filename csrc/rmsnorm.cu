// rmsnorm.cu
//
// RMSNorm (used in LLaMA/Mistral/Qwen/etc. instead of LayerNorm -- no mean
// subtraction, no bias):
//
//   out = x / sqrt(mean(x^2) + eps) * weight
//
// Naive PyTorch does this as: pow, mean, add, rsqrt, mul, mul -- six ops,
// each a full read+write of the row. This kernel computes the reduction
// (mean of squares) and the final scale-and-multiply in a single pass:
// each element of the row is read from global memory exactly once (into a
// block-wide reduction), and written exactly once.

#include <cuda_runtime.h>
#include <math.h>

namespace rmsnorm_kernels {

// One block per row (e.g. one token's hidden vector). blockDim.x threads
// cooperate on the reduction over `hidden_dim`.
__global__ void rmsnorm_kernel(
    const float* __restrict__ x,       // [num_rows, hidden_dim]
    const float* __restrict__ weight,  // [hidden_dim]
    float* __restrict__ out,           // [num_rows, hidden_dim]
    int hidden_dim,
    float eps)
{
    extern __shared__ float shared[];  // blockDim.x floats, partial sums

    long row = blockIdx.x;
    const float* x_row = x + row * hidden_dim;
    float* out_row = out + row * hidden_dim;

    float local_sum_sq = 0.f;
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        float v = x_row[i];
        local_sum_sq += v * v;
    }
    shared[threadIdx.x] = local_sum_sq;
    __syncthreads();

    // Tree reduction in shared memory.
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float mean_sq = shared[0] / hidden_dim;
    float inv_rms = rsqrtf(mean_sq + eps);

    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        out_row[i] = x_row[i] * inv_rms * weight[i];
    }
}

void launch_rmsnorm(
    const float* x, const float* weight, float* out,
    int num_rows, int hidden_dim, float eps,
    cudaStream_t stream)
{
    int threads = 256;
    while (threads > hidden_dim && threads > 32) threads >>= 1;
    size_t shared_bytes = threads * sizeof(float);
    rmsnorm_kernel<<<num_rows, threads, shared_bytes, stream>>>(x, weight, out, hidden_dim, eps);
}

} // namespace rmsnorm_kernels
