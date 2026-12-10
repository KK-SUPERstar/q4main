// qwen4 GEMV FP16 dispatch —— gfx906 实测调优结果的生产化封装
// 数据: ops/gfx906/results/gemv_disp_*.jsonl, gemv_bench sweep (N=256..248320)
// gfx906 结论 (单次定型, 20 warm + 9x20 median):
//   K<=512            -> rows8  (每行 32 线程, 窄 K 下每 CTA 工作量才够)
//   K<1024 / N<=512   -> rows4
//   N<=1024 && K<=2048-> rows4
//   other             -> row (并行度高, lm_head 达 747 GB/s)
// gfx936 未验证: 阈值必须在目标卡重测, 不得沿用 (见 ops/gfx936/README.md)
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace q4g {

__global__ void q4g_row(const __half* __restrict__ W, const __half* __restrict__ x,
                        float* __restrict__ y, int K) {
  const int row = blockIdx.x;
  const int nvec = K >> 3;
  const uint4* __restrict__ wr = reinterpret_cast<const uint4*>(W) + (size_t)row * nvec;
  const uint4* __restrict__ xr = reinterpret_cast<const uint4*>(x);
  float acc = 0.f;
  for (int i = threadIdx.x; i < nvec; i += blockDim.x) {
    uint4 w = wr[i];
    uint4 xv = xr[i];
    const __half2* wh = reinterpret_cast<const __half2*>(&w);
    const __half2* xh = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 wf = __half22float2(wh[j]);
      float2 xf = __half22float2(xh[j]);
      acc += wf.x * xf.x + wf.y * xf.y;
    }
  }
  __shared__ float smem[32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
  if (lane == 0) smem[warp] = acc;
  __syncthreads();
  if (warp == 0) {
    acc = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
    if (lane == 0) y[row] = acc;
  }
}

template <int ROWS>
__global__ void q4g_multirow(const __half* __restrict__ W, const __half* __restrict__ x,
                             float* __restrict__ y, int N, int K) {
  constexpr int TPR = 256 / ROWS;
  constexpr int WPR = TPR / 32;
  const int sub = threadIdx.x & (TPR - 1);
  const int rr = threadIdx.x / TPR;
  const int row = blockIdx.x * ROWS + rr;
  const int nvec = K >> 3;
  __shared__ float red[ROWS][WPR];
  float acc = 0.f;
  if (row < N) {
    const uint4* __restrict__ wr = reinterpret_cast<const uint4*>(W) + (size_t)row * nvec;
    const uint4* __restrict__ xr = reinterpret_cast<const uint4*>(x);
    for (int i = sub; i < nvec; i += TPR) {
      uint4 w = wr[i];
      uint4 xv = xr[i];
      const __half2* wh = reinterpret_cast<const __half2*>(&w);
      const __half2* xh = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 wf = __half22float2(wh[j]);
        float2 xf = __half22float2(xh[j]);
        acc += wf.x * xf.x + wf.y * xf.y;
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
  if ((threadIdx.x & 31) == 0) red[rr][sub >> 5] = acc;
  __syncthreads();
  if (sub == 0 && row < N) {
    float s = red[rr][0];
#pragma unroll
    for (int w = 1; w < WPR; ++w) s += red[rr][w];
    y[row] = s;
  }
}

// 0 = row-per-CTA, 1 = rows4, 2 = rows8; -1 = 不支持
inline int q4g_pick(int N, int K) {
  if (N <= 0 || K <= 0 || (K & 7)) return -1;
  if (K <= 512) return 2;
  if (K < 1024) return 1;
  if (N <= 512) return 1;
  if (N <= 1024 && K <= 2048) return 1;
  return 0;
}

inline hipError_t q4g_gemv_f16(const __half* W, const __half* x, float* y,
                               int N, int K, hipStream_t st = 0) {
  const int impl = q4g_pick(N, K);
  if (impl < 0) return hipErrorInvalidValue;
  if (impl == 2)      q4g_multirow<8><<<(N + 7) / 8, 256, 0, st>>>(W, x, y, N, K);
  else if (impl == 1) q4g_multirow<4><<<(N + 3) / 4, 256, 0, st>>>(W, x, y, N, K);
  else                q4g_row<<<N, 256, 0, st>>>(W, x, y, K);
  return hipGetLastError();
}

}  // namespace q4g
