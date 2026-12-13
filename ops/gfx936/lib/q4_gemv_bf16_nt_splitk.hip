// q4_gemv_bf16_nt_splitk.hip — decode GEMV（NT 布局，合并访问，M<=16）
//
// 语义：C[m,n] = sum_k A[m,k]*W[n,k]，W [N,K] 行主序，A [M,K]。
//
// 相对旧内核（q4_gemv_bf16_nt）修正的三处：
//   1) 旧 grid.x=(N+63)/64，但每个 block 覆盖 256 列 → 同一列被 4 个 block 重复算，
//      DRAM 流量 4x。本文件 grid.x=ceil(N/COLS)，一列一个 warp，无重叠。
//   2) 旧内核 thread 沿列方向，相邻线程地址相差 2*K*2B（8 KB）→ 完全不合并，
//      每次只取 2 B。本文件一个 warp 沿 K 协作，16 B 向量读，全合并。
//   3) 旧内核 K 全链在一线程内顺序累加，CTA 数不足。本文件 split-K：K 切 S 段，
//      二阶段按 z=0..S-1 固定顺序归约。
//
// M 的处理：一个 warp 持有一列的全部 M 个累加器，W 只读一次（不是 M 次）。
//
// 数值：per-lane fp32 累加（两个累加器交替）→ warp tree reduce → 固定顺序跨段求和
//       → 一次 RNE 落 bf16。全程无 atomic、无跨 CTA 竞争，同一输入下逐位可重放。
#pragma once

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace q4gemvsk {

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

union V8 {
  uint4 v;
  uint16_t h[8];
};

// 一个 warp 负责一列 n 与全部 M 行；lane 沿 K 跨步，16 B 一次装载。
template <int MCAP, bool DIRECT = false>
__global__ void gemv_nt_splitk_mk(const uint16_t* __restrict__ A,
                                  const uint16_t* __restrict__ W,
                                  float* __restrict__ P, uint16_t* __restrict__ C, int M, int K, int N,
                                  int kper) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 8 + warp;
  if (n >= N) return;

  const int z = blockIdx.z;
  const int k0 = z * kper;
  if (k0 >= K) return;
  const int k1 = (k0 + kper < K) ? (k0 + kper) : K;

  const uint16_t* __restrict__ w = W + (size_t)n * K;
  const int count = k1 - k0;
  const int vecN = count >> 3;
  const int tail0 = k0 + (vecN << 3);
  const int rem = count - (vecN << 3);

  float acc[MCAP][2];
#pragma unroll
  for (int m = 0; m < MCAP; ++m) {
    acc[m][0] = 0.f;
    acc[m][1] = 0.f;
  }

  for (int i = lane; i < vecN; i += 32) {
    const int kk = k0 + (i << 3);
    V8 wv;
    wv.v = *reinterpret_cast<const uint4*>(w + kk);
#pragma unroll
    for (int m = 0; m < MCAP; ++m) {
      if (m < M) {
        V8 av;
        av.v = *reinterpret_cast<const uint4*>(A + (size_t)m * K + kk);
        acc[m][0] = fmaf(to_f(av.h[0]), to_f(wv.h[0]), acc[m][0]);
        acc[m][1] = fmaf(to_f(av.h[1]), to_f(wv.h[1]), acc[m][1]);
        acc[m][0] = fmaf(to_f(av.h[2]), to_f(wv.h[2]), acc[m][0]);
        acc[m][1] = fmaf(to_f(av.h[3]), to_f(wv.h[3]), acc[m][1]);
        acc[m][0] = fmaf(to_f(av.h[4]), to_f(wv.h[4]), acc[m][0]);
        acc[m][1] = fmaf(to_f(av.h[5]), to_f(wv.h[5]), acc[m][1]);
        acc[m][0] = fmaf(to_f(av.h[6]), to_f(wv.h[6]), acc[m][0]);
        acc[m][1] = fmaf(to_f(av.h[7]), to_f(wv.h[7]), acc[m][1]);
      }
    }
  }
  for (int i = lane; i < rem; i += 32) {
    const int kk = tail0 + i;
    const float wf = to_f(w[kk]);
#pragma unroll
    for (int m = 0; m < MCAP; ++m) {
      if (m < M) acc[m][0] = fmaf(to_f(A[(size_t)m * K + kk]), wf, acc[m][0]);
    }
  }

#pragma unroll
  for (int m = 0; m < MCAP; ++m) {
    if (m < M) {
      float v = acc[m][0] + acc[m][1];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
      if (lane == 0) {
        if constexpr (DIRECT) {
          // Preserve the S=1 reducer's zero-add and BF16 RNE conversion.
          float reduced = 0.f;
          reduced += v;
          C[(size_t)m * N + n] = from_f(reduced);
        } else {
          P[((size_t)z * M + m) * N + n] = v;
        }
      }
    }
  }
}

__global__ void splitk_reduce_mk(const float* __restrict__ P,
                                 uint16_t* __restrict__ C, int M, int N, int S) {
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N) return;
  for (int m = 0; m < M; ++m) {
    float acc = 0.f;
    for (int z = 0; z < S; ++z) acc += P[((size_t)z * M + m) * N + n];
    C[(size_t)m * N + n] = from_f(acc);
  }
}

// split 规划：每段 K 长度取 256 的整数倍，段数不超过 8。
inline int plan_split(int K, int N) {
  if (K < 1 || N < 1) return 1;
  const int ctas_base = (N + 7) / 8;
  int s = 1;
  if (ctas_base < 256) {
    s = (256 + ctas_base - 1) / ctas_base;
    if (s > 8) s = 8;
  }
  const int max_s = K / 256;
  if (max_s >= 1 && s > max_s) s = max_s;
  return (s < 1) ? 1 : s;
}

inline int kper_for(int K, int s) {
  int kper = (K + s - 1) / s;
  return ((kper + 255) / 256) * 256;
}

inline int real_split(int K, int s) {
  const int kper = kper_for(K, s);
  int r = (K + kper - 1) / kper;
  return (r < 1) ? 1 : r;
}

template <int MCAP>
inline void launch_mcap(const void* A, const void* W, float* P, void* C, int M, int K,
                        int N, int kper, int rs, hipStream_t st) {
  dim3 grid((unsigned)((N + 7) / 8), 1, (unsigned)rs);
  if (rs == 1) {
    hipLaunchKernelGGL((gemv_nt_splitk_mk<MCAP, true>), grid, dim3(256), 0, st,
                       (const uint16_t*)A, (const uint16_t*)W, P,
                       (uint16_t*)C, M, K, N, kper);
  } else {
    hipLaunchKernelGGL((gemv_nt_splitk_mk<MCAP, false>), grid, dim3(256), 0, st,
                       (const uint16_t*)A, (const uint16_t*)W, P,
                       (uint16_t*)C, M, K, N, kper);
  }
}

inline int run(const void* A, const void* W, void* C, void* scratch, int M,
               int K, int N, int s, hipStream_t st) {
  const int rs = real_split(K, s);
  const int kper = kper_for(K, s);
  float* P = (float*)scratch;

  if (M <= 1) launch_mcap<1>(A, W, P, C, M, K, N, kper, rs, st);
  else if (M <= 2) launch_mcap<2>(A, W, P, C, M, K, N, kper, rs, st);
  else if (M <= 4) launch_mcap<4>(A, W, P, C, M, K, N, kper, rs, st);
  else if (M <= 8) launch_mcap<8>(A, W, P, C, M, K, N, kper, rs, st);
  else launch_mcap<16>(A, W, P, C, M, K, N, kper, rs, st);

  hipError_t e = hipGetLastError();
  if (e != hipSuccess || rs == 1) return (int)e;

  const int threads = 256;
  dim3 rgrid((unsigned)((N + threads - 1) / threads));
  hipLaunchKernelGGL(splitk_reduce_mk, rgrid, dim3(threads), 0, st,
                     (const float*)P, (uint16_t*)C, M, N, rs);
  return (int)hipGetLastError();
}

}  // namespace q4gemvsk

extern "C" {

// scratch 需 >= split*M*N*4 字节
int q4_gemv_splitk_plan(int K, int N, int* split_out, int* kper_out) {
  if (K < 1 || N < 1) return -4;
  const int s = q4gemvsk::plan_split(K, N);
  *split_out = q4gemvsk::real_split(K, s);
  *kper_out = q4gemvsk::kper_for(K, s);
  return 0;
}

int q4_gemv_bf16_nt_splitk(const void* A, const void* W, void* C, void* scratch,
                           int M, int K, int N, hipStream_t st) {
  if (M < 1 || M > 16 || K < 8 || N < 1) return -4;
  if (!scratch) return -5;
  return q4gemvsk::run(A, W, C, scratch, M, K, N, q4gemvsk::plan_split(K, N), st);
}

int q4_gemv_bf16_nt_splitk_s(const void* A, const void* W, void* C,
                             void* scratch, int M, int K, int N, int split,
                             hipStream_t st) {
  if (M < 1 || M > 16 || K < 8 || N < 1 || split < 1 || split > 16) return -4;
  if (!scratch) return -5;
  return q4gemvsk::run(A, W, C, scratch, M, K, N, split, st);
}

}  // extern "C"
