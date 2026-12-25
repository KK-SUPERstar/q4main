// q4_hc_gemv.hip — decode 路径的 HC 投影 GEMV + 激活 epilogue 融合
//
// 生产背景（vllm/models/qwen4_exp/amd/hyperconnection.py + ops/hc.py）：
//   down+inject: [M, 8192] x [8192, 256+4(+pad)] -> [M, 272]，前 256 列（lora）过
//                hc_silu：y = silu(x/HC)，injection 4 列原样通过（split 语义）
//   up:          [M, 256] x [256, 8192] -> [M, 8192]，全部过 sigmoid（gate_mix 前）
// 现状：两条 GEMM 之后各挂一个独立 elementwise kernel（每 HC 边界 2 次发射）。
// 本文件把 epilogue 融进 GEMV，M=1..16 的小 M decode 场景专用；大 M 仍走框架 GEMM。
//
// 数学正确性：
//   y = sum_k A[m,k]*W[k,n]（bf16 加载，fp32 累加）
//   down:  n<256 -> y = (y/HC)*sigmoid(y/HC)；n>=256 -> y（原样，含 pad 列）
//   up:    y = 1/(1+exp(-y))
//   存储 bf16 RNE；down/up 的 Linear 中间结果也分别先舍入 BF16。
//   顺序差异只在 fp32 累加内部，CPU 差分测试给 1e-3 容差。
#pragma once

#include <hip/hip_runtime.h>

// 不用 __hip_bfloat16：DTK 26.04 头差异导致离线编译不稳。
// 显式 uint16_t 承载 bf16，转换语义固定为 RNE，与 CPU 差分脚本逐位一致。
namespace q4bf {
__device__ __forceinline__ float to_f(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  return __uint_as_float(u);
}
__device__ __forceinline__ uint16_t from_f(float f) {
  uint32_t u = __float_as_uint(f);
  // Inf/NaN 必须单独处理：朴素进位会让尾数全 1 的 NaN 溢出到符号位变成 -0
  if ((u & 0x7F800000u) == 0x7F800000u) {
    uint32_t hi = ((u >> 16) & 0x7FFFu) | ((u >> 31) << 15);
    if ((u & 0x7FFFFFu) != 0u && (hi & 0x7Fu) == 0u) hi |= 1u;  // NaN 尾数保非 0
    return static_cast<uint16_t>(hi);
  }
  uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);  // RNE
  return static_cast<uint16_t>(r >> 16);
}
}  // namespace q4bf

#include <cstdint>

namespace q4hc {

enum class Epilogue : int { kNone = 0, kSiluHC = 1, kSigmoid = 2 };

template <typename T>
__device__ __forceinline__ T sigmoid_f(T x) { return T(1) / (T(1) + expf(-x)); }
__device__ __forceinline__ float silu_f(float x) { return x * sigmoid_f(x); }

// 一个 CTA 覆盖 N 的 64 列（128 线程 × 2 列 bf16x2 向量化），行 = blockIdx.y。
// K 循环读 A[m,k]（广播，L1 友好）+ W[k,n]（线程连续列，合并访存）。
template <Epilogue EP, int HC = 4>
__global__ void hc_gemv_kernel(const uint16_t* __restrict__ A,
                               const uint16_t* __restrict__ W,
                               uint16_t* __restrict__ C,
                               int M, int K, int N) {
  const int m = blockIdx.y;
  const int n0 = blockIdx.x * 256;      // Q4-GRIDFIX: 每块 128 线程 x 2 列 = 256 列
  const int tid = threadIdx.x;          // 0..127
  const int col0 = n0 + tid * 2;        // 每线程 2 列
  float acc0 = 0.f, acc1 = 0.f;
  if (col0 >= N) return;                // Q4-GRIDFIX: 余数 tile 越界列跳过（防 OOB）
  const bool full = col0 + 1 < N;       // 末 tile 余数列只取第一列
  for (int k = 0; k < K; ++k) {
    const float a = q4bf::to_f(A[(size_t)m * K + k]);
    const uint16_t* w = W + (size_t)k * N + col0;
    acc0 = fmaf(a, q4bf::to_f(w[0]), acc0);
    if (full) acc1 = fmaf(a, q4bf::to_f(w[1]), acc1);
  }
  float o0 = acc0, o1 = acc1;
  if (EP == Epilogue::kSiluHC) {
    const float inv = 1.f / (float)HC;
    // Linear writes bf16 before hc_silu consumes it in the reference path.
    o0 = q4bf::to_f(q4bf::from_f(o0));
    o1 = q4bf::to_f(q4bf::from_f(o1));
    if (col0 < 256) o0 = silu_f(o0 * inv);
    if (col0 + 1 < 256) o1 = silu_f(o1 * inv);
  } else if (EP == Epilogue::kSigmoid) {
    o0 = sigmoid_f(o0);
    o1 = sigmoid_f(o1);
  }
  C[(size_t)m * N + col0] = q4bf::from_f(o0);
  if (col0 + 1 < N) C[(size_t)m * N + col0 + 1] = q4bf::from_f(o1);
}

template <Epilogue EP>
int launch(const void* A, const void* W, void* C, int M, int K, int N,
           hipStream_t st) {
  if (M < 1 || M > 16 || N < 1) return -4;
  dim3 grid((unsigned)((N + 255) / 256), (unsigned)M);  // Q4-GRIDFIX: 256 列/块
  hc_gemv_kernel<EP, 4><<<grid, 128, 0, st>>>(
      (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
  return (int)hipGetLastError();
}

}  // namespace q4hc

// ---------------------------------------------------------------------------
// up GEMM + sigmoid + gate_mix 三合一（对应生产 _hc_gate_mix 的整个前置链）
//   生产链：gate = Linear(lora)          [bf16 输出]
//           block_input[n,j] = (1/HC)·Σ_s σ(gate[n, s·HC_DIM+j])·xn[n, s·HC_DIM+j]
//   本内核：g = bf16(Σ_k L[m,k]·W[k, s·HC_DIM+j])，再送 σ。
//   布局：L [M,K]、W [K, HC*HC_DIM]、X [M, HC*HC_DIM]、OUT [M, HC_DIM]。
//   每 CTA 128 个输出列；真实 HC_DIM=2048 时每行 16 CTA，避免单 CTA 串行全宽。
//   L 行先搬 LDS（256 项）。真实模型支持 HC=4、HC_DIM=2048、K=256。
namespace q4hcgm {

template <int HC, int HC_DIM>
__global__ void hc_up_gate_mix_kernel(const uint16_t* __restrict__ L,
                                      const uint16_t* __restrict__ W,
                                      const uint16_t* __restrict__ X,
                                      uint16_t* __restrict__ OUT, int M, int K) {
  constexpr int COLS = HC * HC_DIM;
  const int m = blockIdx.y;
  const int t = threadIdx.x;
  const int j = blockIdx.x * blockDim.x + t;
  __shared__ float ls[256];
  if (t < K) ls[t] = q4bf::to_f(L[(size_t)m * K + t]);
  if (t + blockDim.x < K) ls[t + blockDim.x] = q4bf::to_f(L[(size_t)m * K + t + blockDim.x]);
  __syncthreads();

  if (j >= HC_DIM) return;
  float acc[HC];
#pragma unroll
  for (int s = 0; s < HC; ++s) acc[s] = 0.f;
  for (int k = 0; k < K; ++k) {
    const float l = ls[k];
    const uint16_t* wrow = W + (size_t)k * COLS;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
      acc[s] = fmaf(l, q4bf::to_f(wrow[s * HC_DIM + j]), acc[s]);
    }
  }

  const uint16_t* xrow = X + (size_t)m * COLS;
  float out = 0.f;
#pragma unroll
  for (int s = 0; s < HC; ++s) {
    const float gate = q4bf::to_f(q4bf::from_f(acc[s]));
    out += (1.f / (1.f + __expf(-gate))) * q4bf::to_f(xrow[s * HC_DIM + j]);
  }
  OUT[(size_t)m * HC_DIM + j] = q4bf::from_f(out * (1.f / (float)HC));
}

int launch_up_gate_mix(const void* L, const void* W, const void* X, void* OUT,
                       int M, int K, int hc, int hc_dim, hipStream_t st) {
  if (hc != 4 || (hc_dim != 512 && hc_dim != 2048) || K != 256 || M < 1 || M > 16) return -4;
  dim3 grid((unsigned)((hc_dim + 127) / 128), (unsigned)M);
  if (hc_dim == 2048) {
    hc_up_gate_mix_kernel<4, 2048><<<grid, 128, 0, st>>>(
        (const uint16_t*)L, (const uint16_t*)W, (const uint16_t*)X,
        (uint16_t*)OUT, M, K);
  } else {
    hc_up_gate_mix_kernel<4, 512><<<grid, 128, 0, st>>>(
        (const uint16_t*)L, (const uint16_t*)W, (const uint16_t*)X,
        (uint16_t*)OUT, M, K);
  }
  return (int)hipGetLastError();
}

}  // namespace q4hcgm

extern "C" {

// Candidate dispatch refuses the older 4x512 / no gate-rounding library.
int q4_hc_candidate_abi_version() { return 2; }

// down+inject：N=260 含 pad 时请传 pad 后的 N（256+4+pad），pad 列原样通过。
int q4_hc_gemv_down_silu(const void* A, const void* W, void* C, int M, int K, int N,
                         hipStream_t st) {
  return q4hc::launch<q4hc::Epilogue::kSiluHC>(A, W, C, M, K, N, st);
}

int q4_hc_gemv_up_sigmoid(const void* A, const void* W, void* C, int M, int K, int N,
                          hipStream_t st) {
  return q4hc::launch<q4hc::Epilogue::kSigmoid>(A, W, C, M, K, N, st);
}

// up+sigmoid+gate_mix 三合一：真实生产 L [M,256] × W [256,8192]
// → σ 加权 xn [M,8192] → OUT [M,2048]；M≤16。
int q4_hc_up_gate_mix(const void* L, const void* W, const void* X, void* OUT,
                      int M, int K, int hc, int hc_dim, hipStream_t st) {
  return q4hcgm::launch_up_gate_mix(L, W, X, OUT, M, K, hc, hc_dim, st);
}

}  // extern "C"
