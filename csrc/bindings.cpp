// bindings.cpp
// PyTorch extension entry point exposing the RoPE, RMSNorm, and SwiGLU
// CUDA kernels as Python-callable ops.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>

namespace rope_kernels {
void launch_rope(const float* x, float* out, const float* cos_table, const float* sin_table,
                  const long* position_ids, int B, int H, int S, int D, cudaStream_t stream);
}
namespace rmsnorm_kernels {
void launch_rmsnorm(const float* x, const float* weight, float* out,
                     int num_rows, int hidden_dim, float eps, cudaStream_t stream);
}
namespace swiglu_kernels {
void launch_swiglu(const float* gate, const float* up, float* out, long n, cudaStream_t stream);
}

static void check_cuda_f32(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must be float32");
}

// ---------------------------------------------------------------------
// RoPE: rotates Q and K in place of a single kernel call each, sharing
// one precomputed cos/sin table between both calls.
// ---------------------------------------------------------------------
std::vector<torch::Tensor> apply_rope_qk(
    torch::Tensor Q, torch::Tensor K,
    torch::Tensor cos_table, torch::Tensor sin_table,
    c10::optional<torch::Tensor> position_ids)
{
    check_cuda_f32(Q, "Q");
    check_cuda_f32(K, "K");
    check_cuda_f32(cos_table, "cos_table");
    check_cuda_f32(sin_table, "sin_table");
    TORCH_CHECK(Q.dim() == 4 && K.dim() == 4, "Q, K must be [batch, heads, seq_len, head_dim]");

    auto Qc = Q.contiguous();
    auto Kc = K.contiguous();
    auto cos_c = cos_table.contiguous();
    auto sin_c = sin_table.contiguous();

    const long* pos_ptr = nullptr;
    torch::Tensor pos_c;
    if (position_ids.has_value()) {
        pos_c = position_ids.value().to(torch::kInt64).contiguous();
        pos_ptr = pos_c.data_ptr<int64_t>();
    }

    auto Q_out = torch::empty_like(Qc);
    auto K_out = torch::empty_like(Kc);
    auto stream = at::cuda::getCurrentCUDAStream();

    int Bq = Qc.size(0), Hq = Qc.size(1), Sq = Qc.size(2), D = Qc.size(3);
    rope_kernels::launch_rope(Qc.data_ptr<float>(), Q_out.data_ptr<float>(),
                               cos_c.data_ptr<float>(), sin_c.data_ptr<float>(),
                               pos_ptr, Bq, Hq, Sq, D, stream);

    int Bk = Kc.size(0), Hk = Kc.size(1), Sk = Kc.size(2), Dk = Kc.size(3);
    TORCH_CHECK(Dk == D, "Q and K must have the same head_dim");
    rope_kernels::launch_rope(Kc.data_ptr<float>(), K_out.data_ptr<float>(),
                               cos_c.data_ptr<float>(), sin_c.data_ptr<float>(),
                               pos_ptr, Bk, Hk, Sk, Dk, stream);

    return {Q_out, K_out};
}

// ---------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------
torch::Tensor rmsnorm_forward(torch::Tensor x, torch::Tensor weight, double eps) {
    check_cuda_f32(x, "x");
    check_cuda_f32(weight, "weight");
    auto xc = x.contiguous();
    auto wc = weight.contiguous();

    int hidden_dim = xc.size(-1);
    long num_rows = xc.numel() / hidden_dim;
    TORCH_CHECK(wc.numel() == hidden_dim, "weight must have size hidden_dim");

    auto out = torch::empty_like(xc);
    rmsnorm_kernels::launch_rmsnorm(
        xc.data_ptr<float>(), wc.data_ptr<float>(), out.data_ptr<float>(),
        num_rows, hidden_dim, static_cast<float>(eps),
        at::cuda::getCurrentCUDAStream());
    return out;
}

// ---------------------------------------------------------------------
// SwiGLU
// ---------------------------------------------------------------------
torch::Tensor swiglu_forward(torch::Tensor gate, torch::Tensor up) {
    check_cuda_f32(gate, "gate");
    check_cuda_f32(up, "up");
    TORCH_CHECK(gate.sizes() == up.sizes(), "gate and up must have the same shape");
    auto gc = gate.contiguous();
    auto uc = up.contiguous();

    auto out = torch::empty_like(gc);
    swiglu_kernels::launch_swiglu(
        gc.data_ptr<float>(), uc.data_ptr<float>(), out.data_ptr<float>(),
        gc.numel(), at::cuda::getCurrentCUDAStream());
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("apply_rope_qk", &apply_rope_qk, "Fused RoPE for Q and K (CUDA)",
          py::arg("Q"), py::arg("K"), py::arg("cos_table"), py::arg("sin_table"),
          py::arg("position_ids") = py::none());
    m.def("rmsnorm_forward", &rmsnorm_forward, "Fused RMSNorm forward (CUDA)",
          py::arg("x"), py::arg("weight"), py::arg("eps") = 1e-6);
    m.def("swiglu_forward", &swiglu_forward, "Fused SwiGLU activation (CUDA)",
          py::arg("gate"), py::arg("up"));
}
