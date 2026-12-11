// q4_gemv_bf16_nt.hip — 通用 Decode GEMV 的 NT 布局变体（R06）
//
// 背景（生产接线数学建模）：生产 Linear 权重为 [N, K] 行主序（out-major），
// 通用 hc_gemv_kernel 要求 W [K, N]（k-major）。直接接线需转置拷贝
// （lm_head/o_proj 权重百 MB 级，每 step 拷贝 Roofline 否决）。
// 本变体内核内按 W[n*K + k] 访问，零拷贝直连生产权重。
//
// 数学语义（与 q4_gemv_bf16 逐位同构，仅布局不同）：
//   C[m,n] = Σ_k A[m,k]·W[n,k]   （bf16→fp32，fp32 累加，RNE 存储）
//   M=1..16 decode 小 M；N/K 任意。
#pragma once

#include <hip/hip_runtime.h>

// q4bf 本地定义（__device__ __forceinline__，无链接符号，与 q4_hc_gemv.hip 内定义逐位一致）
namespace q4bf {
__device__ __forceinline__ float to_f(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  return __uint_as_float(u);
}
__device__ __forceinline__ uint16_t from_f(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7F800000u) == 0x7F800000u) {
    uint32_t hi = ((u >> 16) & 0x7FFFu) | ((u >> 31) << 15);
    if ((u & 0x7FFFFFu) != 0u && (hi & 0x7Fu) == 0u) hi |= 1u;
    return static_cast<uint16_t>(hi);
  }
  uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(r >> 16);
}
}  // namespace q4bf

namespace q4gemvnt {

// NT 布局 GEMV：CTA (m, n-tile)，线程 t 负责 col0=t*2 与 col0+1。
// W 按 [n][k] 访问：W + n*K + k。
template <int M>
__global__ void gemv_nt_k(const uint16_t* __restrict__ A,
                          const uint16_t* __restrict__ W,
                          uint16_t* __restrict__ C, int K, int N) {
  const int m = blockIdx.y;
  const int n0 = blockIdx.x * 64;
  const int tid = threadIdx.x;  // 0..127
  const int col0 = n0 + tid * 2;
  const bool full = col0 + 1 < N;
  float acc0 = 0.f, acc1 = 0.f;
  if (col0 < N) {
    const uint16_t* __restrict__ w0 = W + (size_t)col0 * K;
    const uint16_t* __restrict__ a = A + (size_t)m * K;
    for (int k = 0; k < K; ++k) {
      const float av = q4bf::to_f(a[k]);
      acc0 = fmaf(av, q4bf::to_f(w0[k]), acc0);
      if (full) {
        const uint16_t* __restrict__ w1 = W + (size_t)(col0 + 1) * K;
        acc1 = fmaf(av, q4bf::to_f(w1[k]), acc1);
      }
    }
  }
  if (col0 < N) C[(size_t)m * N + col0] = q4bf::from_f(acc0);
  if (full) C[(size_t)m * N + col0 + 1] = q4bf::from_f(acc1);
}

int launch_nt(const void* A, const void* W, void* C, int M, int K, int N,
              hipStream_t st) {
  if (M < 1 || M > 16 || N < 1 || K < 1) return -4;
  dim3 grid((unsigned)((N + 63) / 64), (unsigned)M);
  if (M == 1) {
    gemv_nt_k<1><<<grid, 128, 0, st>>>((const uint16_t*)A, (const uint16_t*)W,
                                      (uint16_t*)C, K, N);
  } else if (M == 2) {
    gemv_nt_k<2><<<grid, 128, 0, st>>>((const uint16_t*)A, (const uint16_t*)W,
                                      (uint16_t*)C, K, N);
  } else if (M == 4) {
    gemv_nt_k<4><<<grid, 128, 0, st>>>((const uint16_t*)A, (const uint16_t*)W,
                                      (uint16_t*)C, K, N);
  } else if (M == 8) {
    gemv_nt_k<8><<<grid, 128, 0, st>>>((const uint16_t*)A, (const uint16_t*)W,
                                      (uint16_t*)C, K, N);
  } else if (M == 16) {
    gemv_nt_k<16><<<grid, 128, 0, st>>>((const uint16_t*)A, (const uint16_t*)W,
                                       (uint16_t*)C, K, N);
  } else {
    gemv_nt_k<1><<<grid, 128, 0, st>>>((const uint16_t*)A, (const uint16_t*)W,
                                      (uint16_t*)C, K, N);
  }
  return (int)hipGetLastError();
}

}  // namespace q4gemvnt

extern "C" {

// NT 布局：W [N, K] 行主序（生产 Linear 权重原生布局，零拷贝）。
int q4_gemv_bf16_nt(const void* A, const void* W, void* C, int M, int K, int N,
                    hipStream_t st) {
  return q4gemvnt::launch_nt(A, W, C, M, K, N, st);
}

}  // extern "C"
