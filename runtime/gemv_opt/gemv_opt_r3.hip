#include <cstdio>
#include <unistd.h>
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
//
// R09（① reduce 融合）：新增 gemv_nt_splitk_fused / q4_gemv_bf16_nt_splitk_fused。
//   单核完成「split-K 分段 + 固定顺序归约」，消除独立 splitk_reduce_mk 发射。
//   相位1 与 gemv_nt_splitk_mk<MCAP,false> 逐位相同；末块（threadfence+counter 判定）
//   按 z=0..rs-1 固定顺序归约，加法序列与 splitk_reduce_mk 完全一致 → 输出逐位等价。
//   atomic 仅作用于 counter（判定末块），不作用于数据，归约顺序确定 → 逐位可重放。
//   保留 grid=(bx,z) 满并行（不把 z 收进单 CTA，避免小 N 少 CTA 退化）。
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

// R09 ① 融合核：相位1 同 gemv_nt_splitk_mk<MCAP,false>，末块固定顺序归约。
template <int MCAP>
__global__ void gemv_nt_splitk_fused(const uint16_t* __restrict__ A,
                                     const uint16_t* __restrict__ W,
                                     float* __restrict__ P, uint16_t* __restrict__ C,
                                     unsigned int* __restrict__ counter,
                                     int M, int K, int N, int kper, int rs) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 8 + warp;
  const int z = blockIdx.z;

  // ---- 相位1：分段部分和（与 gemv_nt_splitk_mk<MCAP,false> 逐位相同）----
  if (n < N) {
    const int k0 = z * kper;
    if (k0 < K) {
      const int k1 = (k0 + kper < K) ? (k0 + kper) : K;
      const uint16_t* __restrict__ w = W + (size_t)n * K;
      const int count = k1 - k0;
      const int vecN = count >> 3;
      const int tail0 = k0 + (vecN << 3);
      const int rem = count - (vecN << 3);
      float acc[MCAP][2];
#pragma unroll
      for (int m = 0; m < MCAP; ++m) { acc[m][0] = 0.f; acc[m][1] = 0.f; }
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
          if (lane == 0) P[((size_t)z * M + m) * N + n] = v;
        }
      }
    }
  }

  // ---- fence + 末块判定（counter 仅用于计数，不作用于数据）----
  __threadfence();
  __syncthreads();
  __shared__ bool isLast;
  if (threadIdx.x == 0) {
    unsigned int t = atomicAdd(counter, 1u);
    isLast = (t == gridDim.x * gridDim.z - 1u);
  }
  __syncthreads();

  // ---- 相位2：固定顺序归约（加法序列与 splitk_reduce_mk 完全一致）----
  if (isLast) {
    for (int nn = threadIdx.x; nn < N; nn += blockDim.x) {
      for (int m = 0; m < M; ++m) {
        float acc = 0.f;
        for (int zz = 0; zz < rs; ++zz) acc += P[((size_t)zz * M + m) * N + nn];
        C[(size_t)m * N + nn] = from_f(acc);
      }
    }
    if (threadIdx.x == 0) *counter = 0u;  // 复位，供下一次调用（同流串行）
  }
}


// ---------------------------------------------------------------------------
// R25 候选A：按输出列分组并行归约（fused_cg）
//   原 fused：全局单 counter，最后到达的 1 个 CTA 归约全部 N 列（单 CTA 尾延迟）。
//   fused_cg：每个 blockIdx.x（8 列一组）独立 counter，组内最后一个 z CTA
//             只归约自己这 8 列（cols*M 个输出），各组完全并行。
//   counter 数组长度 B=ceil(N/8)，初值 0，核内自复位。
//   归约加法序列仍为 z=0..rs-1 固定顺序（初值 0.f），与原实现逐位一致。
// ---------------------------------------------------------------------------
template <int MCAP, bool HC_DOWN = false>
__global__ void gemv_nt_splitk_fused_cg(const uint16_t* __restrict__ A,
                                        const uint16_t* __restrict__ W,
                                        float* __restrict__ P, uint16_t* __restrict__ C,
                                        unsigned int* __restrict__ counters,
                                        int M, int K, int N, int kper, int rs) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 8 + warp;
  const int z = blockIdx.z;

  // 相位1：分段部分和，与 gemv_nt_splitk_mk<MCAP,false> 逐位相同。
  if (n < N) {
    const int k0 = z * kper;
    if (k0 < K) {
      const int k1 = (k0 + kper < K) ? (k0 + kper) : K;
      const uint16_t* __restrict__ w = W + (size_t)n * K;
      const int count = k1 - k0;
      const int vecN = count >> 3;
      const int tail0 = k0 + (vecN << 3);
      const int rem = count - (vecN << 3);
      float acc[MCAP][2];
#pragma unroll
      for (int m = 0; m < MCAP; ++m) { acc[m][0] = 0.f; acc[m][1] = 0.f; }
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
          if (lane == 0) P[((size_t)z * M + m) * N + n] = v;
        }
      }
    }
  }

  // 组内最后到达的 CTA 负责该列组归约。
  __threadfence();
  __syncthreads();
  __shared__ bool isLast;
  if (threadIdx.x == 0) {
    unsigned int t = atomicAdd(counters + blockIdx.x, 1u);
    isLast = (t == (unsigned int)rs - 1u);
  }
  __syncthreads();

  if (isLast) {
    const int n0 = blockIdx.x * 8;
    const int cols = (N - n0 < 8) ? (N - n0) : 8;
    const int total = cols * M;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
      const int c = idx % cols;
      const int m = idx / cols;
      const int nn = n0 + c;
      float acc = 0.f;
      for (int zz = 0; zz < rs; ++zz) acc += P[((size_t)zz * M + m) * N + nn];
      uint16_t value = from_f(acc);
      if constexpr (HC_DOWN) {
        // Preserve the BF16 boundary and leave injection and padding intact.
        if (nn < 256) {
          const float v = to_f(value) * .25f;
          value = from_f(v * (1.f / (1.f + expf(-v))));
        }
      }
      C[(size_t)m * N + nn] = value;
    }
    if (threadIdx.x == 0) counters[blockIdx.x] = 0u;  // 自复位（同流串行）
  }
}

// ---------------------------------------------------------------------------
// R25 候选B：独立二阶段归约核 v2（split-k 主核不变 + 独立高并行归约核）
//   原 splitk_reduce_mk：grid=(ceil(N/256)), 每线程 1 列，循环 M*S，标量读。
//   v2：grid=(ceil(N/4/128), M)，每线程负责一行 m 的连续 4 列，float4 读 P
//       （要求 N%4==0；否则走 scalar 版），累加顺序仍为 z=0..rs-1、初值 0.f。
// ---------------------------------------------------------------------------
__global__ void splitk_reduce_v2_vec(const float* __restrict__ P,
                                     uint16_t* __restrict__ C,
                                     int M, int N, int rs) {
  const int m = blockIdx.y;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const int n0 = t * 4;
  if (n0 >= N) return;
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  for (int z = 0; z < rs; ++z) {
    const float4 v = *reinterpret_cast<const float4*>(P + ((size_t)z * M + m) * N + n0);
    a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
  }
  uint16_t* c = C + (size_t)m * N + n0;
  c[0] = from_f(a0); c[1] = from_f(a1); c[2] = from_f(a2); c[3] = from_f(a3);
}

__global__ void splitk_reduce_v2_scalar(const float* __restrict__ P,
                                        uint16_t* __restrict__ C,
                                        int M, int N, int rs) {
  const int m = blockIdx.y;
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N) return;
  float acc = 0.f;
  for (int z = 0; z < rs; ++z) acc += P[((size_t)z * M + m) * N + n];
  C[(size_t)m * N + n] = from_f(acc);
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
  hipLaunchKernelGGL(q4gemvsk::splitk_reduce_mk, rgrid, dim3(threads), 0, st,
                     (const float*)P, (uint16_t*)C, M, N, rs);
  return (int)hipGetLastError();
}

// R09 ① 融合 launch：rs==1 走 DIRECT 单核；rs>1 走融合单核（末块归约）。
template <int MCAP>
inline void launch_fused(const void* A, const void* W, float* P, void* C,
                         unsigned int* counter, int M, int K, int N, int kper,
                         int rs, hipStream_t st) {
  dim3 grid((unsigned)((N + 7) / 8), 1, (unsigned)rs);
  if (rs == 1) {
    hipLaunchKernelGGL((gemv_nt_splitk_mk<MCAP, true>), grid, dim3(256), 0, st,
                       (const uint16_t*)A, (const uint16_t*)W, P,
                       (uint16_t*)C, M, K, N, kper);
  } else {
    hipLaunchKernelGGL((gemv_nt_splitk_fused<MCAP>), grid, dim3(256), 0, st,
                       (const uint16_t*)A, (const uint16_t*)W, P,
                       (uint16_t*)C, counter, M, K, N, kper, rs);
  }
}

inline int run_fused(const void* A, const void* W, void* C, void* scratch,
                     unsigned int* counter, int M, int K, int N, int s,
                     hipStream_t st) {
  const int rs = real_split(K, s);
  const int kper = kper_for(K, s);
  float* P = (float*)scratch;
  if (M <= 1) launch_fused<1>(A, W, P, C, counter, M, K, N, kper, rs, st);
  else if (M <= 2) launch_fused<2>(A, W, P, C, counter, M, K, N, kper, rs, st);
  else if (M <= 4) launch_fused<4>(A, W, P, C, counter, M, K, N, kper, rs, st);
  else if (M <= 8) launch_fused<8>(A, W, P, C, counter, M, K, N, kper, rs, st);
  else launch_fused<16>(A, W, P, C, counter, M, K, N, kper, rs, st);
  return (int)hipGetLastError();
}


// R25 候选A launch：counters 需长度 ceil(N/8) 且全 0，核内自复位。
template <int MCAP, bool HC_DOWN = false>
inline void launch_fused_cg(const void* A, const void* W, float* P, void* C,
                            unsigned int* counters, int M, int K, int N, int kper,
                            int rs, hipStream_t st) {
  dim3 grid((unsigned)((N + 7) / 8), 1, (unsigned)rs);
  if (rs == 1) {
    hipLaunchKernelGGL((gemv_nt_splitk_mk<MCAP, true>), grid, dim3(256), 0, st,
                       (const uint16_t*)A, (const uint16_t*)W, P,
                       (uint16_t*)C, M, K, N, kper);
  } else {
    hipLaunchKernelGGL((gemv_nt_splitk_fused_cg<MCAP, HC_DOWN>), grid, dim3(256), 0, st,
                       (const uint16_t*)A, (const uint16_t*)W, P,
                       (uint16_t*)C, counters, M, K, N, kper, rs);
  }
}

inline int run_fused_cg(const void* A, const void* W, void* C, void* scratch,
                        unsigned int* counters, int M, int K, int N, int s,
                        hipStream_t st) {
  const int rs = real_split(K, s);
  const int kper = kper_for(K, s);
  float* P = (float*)scratch;
  if (M <= 1) launch_fused_cg<1>(A, W, P, C, counters, M, K, N, kper, rs, st);
  else if (M <= 2) launch_fused_cg<2>(A, W, P, C, counters, M, K, N, kper, rs, st);
  else if (M <= 4) launch_fused_cg<4>(A, W, P, C, counters, M, K, N, kper, rs, st);
  else if (M <= 8) launch_fused_cg<8>(A, W, P, C, counters, M, K, N, kper, rs, st);
  else launch_fused_cg<16>(A, W, P, C, counters, M, K, N, kper, rs, st);
  return (int)hipGetLastError();
}

// R25 候选B：stage1（原分段核）+ 独立 v2 归约核。
inline void launch_reduce_v2(const float* P, void* C, int M, int N, int rs, hipStream_t st) {
  const int threads = 128;
  if ((N & 3) == 0) {
    dim3 rgrid((unsigned)((N / 4 + threads - 1) / threads), (unsigned)M, 1);
    hipLaunchKernelGGL(splitk_reduce_v2_vec, rgrid, dim3(threads), 0, st,
                       P, (uint16_t*)C, M, N, rs);
  } else {
    dim3 rgrid((unsigned)((N + threads - 1) / threads), (unsigned)M, 1);
    hipLaunchKernelGGL(splitk_reduce_v2_scalar, rgrid, dim3(threads), 0, st,
                       P, (uint16_t*)C, M, N, rs);
  }
}

inline int run_twostage_v2(const void* A, const void* W, void* C, void* scratch,
                           int M, int K, int N, int s, hipStream_t st) {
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
  launch_reduce_v2((const float*)P, C, M, N, rs, st);
  return (int)hipGetLastError();
}

// 仅 stage1（用于隔离归约耗时）；rs==1 时即完整计算。
inline int run_stage1_only(const void* A, const void* W, void* C, void* scratch,
                           int M, int K, int N, int s, hipStream_t st) {
  const int rs = real_split(K, s);
  const int kper = kper_for(K, s);
  float* P = (float*)scratch;
  if (M <= 1) launch_mcap<1>(A, W, P, C, M, K, N, kper, rs, st);
  else if (M <= 2) launch_mcap<2>(A, W, P, C, M, K, N, kper, rs, st);
  else if (M <= 4) launch_mcap<4>(A, W, P, C, M, K, N, kper, rs, st);
  else if (M <= 8) launch_mcap<8>(A, W, P, C, M, K, N, kper, rs, st);
  else launch_mcap<16>(A, W, P, C, M, K, N, kper, rs, st);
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

// R09 ① 融合入口：counter 需为设备端 1 个 uint32、初值 0（每次调用后自复位）。
int q4_gemv_bf16_nt_splitk_fused(const void* A, const void* W, void* C,
                                 void* scratch, unsigned int* counter,
                                 int M, int K, int N, hipStream_t st) {
  if (M < 1 || M > 16 || K < 8 || N < 1) return -4;
  if (!scratch || !counter) return -5;
  return q4gemvsk::run_fused(A, W, C, scratch, counter, M, K, N,
                             q4gemvsk::plan_split(K, N), st);
}


// R25 候选A入口：counters 为设备端 ceil(N/8) 个 uint32、初值 0（每次调用后自复位）。
int q4_gemv_bf16_nt_splitk_fused_cg_orig(const void* A, const void* W, void* C,
                                    void* scratch, unsigned int* counters,
                                    int M, int K, int N, hipStream_t st) {
  if (M < 1 || M > 16 || K < 8 || N < 1) return -4;
  if (!scratch || !counters) return -5;
  return q4gemvsk::run_fused_cg(A, W, C, scratch, counters, M, K, N,
                                q4gemvsk::plan_split(K, N), st);
}

// R25 候选B入口：独立二阶段（原阶段1 + v2 归约核）。
int q4_gemv_bf16_nt_splitk_twostage_v2(const void* A, const void* W, void* C,
                                       void* scratch, int M, int K, int N,
                                       hipStream_t st) {
  if (M < 1 || M > 16 || K < 8 || N < 1) return -4;
  if (!scratch) return -5;
  return q4gemvsk::run_twostage_v2(A, W, C, scratch, M, K, N,
                                   q4gemvsk::plan_split(K, N), st);
}

// 测量辅助：只跑阶段1（分段核）。
int q4_gemv_bf16_nt_splitk_stage1(const void* A, const void* W, void* C,
                                  void* scratch, int M, int K, int N,
                                  hipStream_t st) {
  if (M < 1 || M > 16 || K < 8 || N < 1) return -4;
  if (!scratch) return -5;
  return q4gemvsk::run_stage1_only(A, W, C, scratch, M, K, N,
                                   q4gemvsk::plan_split(K, N), st);
}

// 测量辅助：只跑原归约核 splitk_reduce_mk。
int q4_gemv_bf16_nt_splitk_reduce_orig(const void* P, void* C, int M, int N, int rs,
                                       hipStream_t st) {
  if (M < 1 || M > 16 || N < 1 || rs < 1 || rs > 16) return -4;
  const int threads = 256;
  dim3 rgrid((unsigned)((N + threads - 1) / threads));
  hipLaunchKernelGGL(q4gemvsk::splitk_reduce_mk, rgrid, dim3(threads), 0, st,
                     (const float*)P, (uint16_t*)C, M, N, rs);
  return (int)hipGetLastError();
}

// 测量辅助：只跑 v2 归约核。
int q4_gemv_bf16_nt_splitk_reduce_v2(const void* P, void* C, int M, int N, int rs,
                                     hipStream_t st) {
  if (M < 1 || M > 16 || N < 1 || rs < 1 || rs > 16) return -4;
  q4gemvsk::launch_reduce_v2((const float*)P, C, M, N, rs, st);
  return (int)hipGetLastError();
}

}  // extern "C"
// ===== Bit-exact optimization candidates (Q4 GEMV P0) =====
// Invariants preserved vs q4gemvsk::gemv_nt_splitk_fused_cg / gemv_nt_splitk_mk<DIRECT>:
//  - exact same split plan (plan_split / real_split / kper_for) and k0/kper per z;
//  - exact same lane->K mapping (i = lane + k*32, uint4 chunks kk = k0 + i*8);
//  - exact same per-lane acc[m][0]/acc[m][1] alternation order over ascending i;
//  - exact same v = acc[0]+acc[1] and __shfl_down(16,8,4,2,1) reduction tree;
//  - exact same DIRECT reduced=0.f; reduced+=v and CG reduce acc=0.f; acc+=P[zz] z-order;
//  - exact same CG counter group mapping and __threadfence/__syncthreads protocol.
#include <cstdlib>

namespace q4gemvopt {

__device__ __forceinline__ float to_f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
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
union V8 { uint4 v; uint16_t h[8]; };

template <int MCAP>
__device__ __forceinline__ void fma_vec(V8 wv, V8 av, float& a0, float& a1) {
  a0 = fmaf(to_f(av.h[0]), to_f(wv.h[0]), a0);
  a1 = fmaf(to_f(av.h[1]), to_f(wv.h[1]), a1);
  a0 = fmaf(to_f(av.h[2]), to_f(wv.h[2]), a0);
  a1 = fmaf(to_f(av.h[3]), to_f(wv.h[3]), a1);
  a0 = fmaf(to_f(av.h[4]), to_f(wv.h[4]), a0);
  a1 = fmaf(to_f(av.h[5]), to_f(wv.h[5]), a1);
  a0 = fmaf(to_f(av.h[6]), to_f(wv.h[6]), a0);
  a1 = fmaf(to_f(av.h[7]), to_f(wv.h[7]), a1);
}

// rs == 1 direct path; CW columns per warp, UB uint4 chunks batched per lane per iteration.
template <int MCAP, int CW, int UB>
__global__ void __launch_bounds__(256) gemv_opt_mk(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C, int M, int K, int N) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nb = (blockIdx.x * 8 + warp) * CW;
  if (nb >= N) return;
  const int vecN = K >> 3;
  const int tail0 = vecN << 3;
  const int rem = K - tail0;

  float acc[CW][MCAP][2];
#pragma unroll
  for (int c = 0; c < CW; ++c)
#pragma unroll
    for (int m = 0; m < MCAP; ++m) { acc[c][m][0] = 0.f; acc[c][m][1] = 0.f; }

  const uint16_t* __restrict__ Wc[CW];
#pragma unroll
  for (int c = 0; c < CW; ++c) Wc[c] = W + (size_t)(nb + c < N ? nb + c : nb) * K;

  constexpr int STEP = UB * 32;
  for (int base = 0; base + STEP <= vecN; base += STEP) {
    V8 wv[CW][UB];
    V8 av[MCAP][UB];
#pragma unroll
    for (int c = 0; c < CW; ++c)
#pragma unroll
      for (int u = 0; u < UB; ++u)
        if (nb + c < N) wv[c][u].v = *reinterpret_cast<const uint4*>(Wc[c] + ((base + lane) << 3) + u * 256);
#pragma unroll
    for (int m = 0; m < MCAP; ++m)
#pragma unroll
      for (int u = 0; u < UB; ++u)
        av[m][u].v = *reinterpret_cast<const uint4*>(A + (size_t)m * K + ((base + lane) << 3) + u * 256);
#pragma unroll
    for (int u = 0; u < UB; ++u) {
#pragma unroll
      for (int c = 0; c < CW; ++c) {
        if (nb + c < N) {
#pragma unroll
          for (int m = 0; m < MCAP; ++m) fma_vec<MCAP>(wv[c][u], av[m][u], acc[c][m][0], acc[c][m][1]);
        }
      }
    }
  }
  for (int i = (vecN / STEP) * STEP + lane; i < vecN; i += 32) {
    const int kk = i << 3;
    V8 wv[CW], av[MCAP];
#pragma unroll
    for (int c = 0; c < CW; ++c) if (nb + c < N) wv[c].v = *reinterpret_cast<const uint4*>(Wc[c] + kk);
#pragma unroll
    for (int m = 0; m < MCAP; ++m) av[m].v = *reinterpret_cast<const uint4*>(A + (size_t)m * K + kk);
#pragma unroll
    for (int c = 0; c < CW; ++c)
      if (nb + c < N)
#pragma unroll
        for (int m = 0; m < MCAP; ++m) fma_vec<MCAP>(wv[c], av[m], acc[c][m][0], acc[c][m][1]);
  }
  for (int i = lane; i < rem; i += 32) {
    const int kk = tail0 + i;
#pragma unroll
    for (int c = 0; c < CW; ++c) {
      if (nb + c < N) {
        const float wf = to_f(Wc[c][kk]);
#pragma unroll
        for (int m = 0; m < MCAP; ++m) acc[c][m][0] = fmaf(to_f(A[(size_t)m * K + kk]), wf, acc[c][m][0]);
      }
    }
  }
#pragma unroll
  for (int c = 0; c < CW; ++c) {
    const int n = nb + c;
    if (n < N) {
#pragma unroll
      for (int m = 0; m < MCAP; ++m) {
        float v = acc[c][m][0] + acc[c][m][1];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
        if (lane == 0) {
          float reduced = 0.f;
          reduced += v;
          C[(size_t)m * N + n] = from_f(reduced);
        }
      }
    }
  }
}

// rs > 1 fused_cg equivalent with 4-chunk batched loads and prefetched reduce.
template <int MCAP, int RS>
__global__ void __launch_bounds__(256) gemv_opt_cg(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W,
    float* __restrict__ P, uint16_t* __restrict__ C,
    unsigned int* __restrict__ counters, int M, int K, int N, int kper) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 8 + warp;
  const int z = blockIdx.z;
  if (n < N) {
    const int k0 = z * kper;
    if (k0 < K) {
      const int k1 = (k0 + kper < K) ? (k0 + kper) : K;
      const uint16_t* __restrict__ w = W + (size_t)n * K;
      const int count = k1 - k0;
      const int vecN = count >> 3;
      const int tail0 = k0 + (vecN << 3);
      const int rem = count - (vecN << 3);
      float acc[MCAP][2];
#pragma unroll
      for (int m = 0; m < MCAP; ++m) { acc[m][0] = 0.f; acc[m][1] = 0.f; }
      for (int base = 0; base + 128 <= vecN; base += 128) {
        V8 wv[4], av[MCAP][4];
#pragma unroll
        for (int u = 0; u < 4; ++u) wv[u].v = *reinterpret_cast<const uint4*>(w + k0 + ((base + lane) << 3) + u * 256);
#pragma unroll
        for (int m = 0; m < MCAP; ++m)
#pragma unroll
          for (int u = 0; u < 4; ++u)
            av[m][u].v = *reinterpret_cast<const uint4*>(A + (size_t)m * K + k0 + ((base + lane) << 3) + u * 256);
#pragma unroll
        for (int u = 0; u < 4; ++u)
#pragma unroll
          for (int m = 0; m < MCAP; ++m) fma_vec<MCAP>(wv[u], av[m][u], acc[m][0], acc[m][1]);
      }
      for (int i = (vecN / 128) * 128 + lane; i < vecN; i += 32) {
        const int kk = k0 + (i << 3);
        V8 wv, av[MCAP];
        wv.v = *reinterpret_cast<const uint4*>(w + kk);
#pragma unroll
        for (int m = 0; m < MCAP; ++m) av[m].v = *reinterpret_cast<const uint4*>(A + (size_t)m * K + kk);
#pragma unroll
        for (int m = 0; m < MCAP; ++m) fma_vec<MCAP>(wv, av[m], acc[m][0], acc[m][1]);
      }
      for (int i = lane; i < rem; i += 32) {
        const int kk = tail0 + i;
        const float wf = to_f(w[kk]);
#pragma unroll
        for (int m = 0; m < MCAP; ++m) acc[m][0] = fmaf(to_f(A[(size_t)m * K + kk]), wf, acc[m][0]);
      }
#pragma unroll
      for (int m = 0; m < MCAP; ++m) {
        float v = acc[m][0] + acc[m][1];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
        if (lane == 0) P[((size_t)z * M + m) * N + n] = v;
      }
    }
  }
  __threadfence();
  __syncthreads();
  __shared__ bool isLast;
  if (threadIdx.x == 0) {
    unsigned int t = atomicAdd(counters + blockIdx.x, 1u);
    isLast = (t == (unsigned int)(RS - 1));
  }
  __syncthreads();
  if (isLast) {
    const int n0 = blockIdx.x * 8;
    const int cols = (N - n0 < 8) ? (N - n0) : 8;
    const int total = cols * M;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
      const int c = idx % cols;
      const int m = idx / cols;
      const int nn = n0 + c;
      float pv[RS];
#pragma unroll
      for (int zz = 0; zz < RS; ++zz) pv[zz] = P[((size_t)zz * M + m) * N + nn];
      float acc = 0.f;
#pragma unroll
      for (int zz = 0; zz < RS; ++zz) acc += pv[zz];
      C[(size_t)m * N + nn] = from_f(acc);
    }
    if (threadIdx.x == 0) counters[blockIdx.x] = 0u;
  }
}

template <int MCAP>
inline void launch_cg_rs(const void* A, const void* W, float* P, void* C, unsigned int* counters,
                         int M, int K, int N, int kper, int rs, hipStream_t st) {
  dim3 grid((unsigned)((N + 7) / 8), 1, (unsigned)rs);
  if (rs == 8) hipLaunchKernelGGL((gemv_opt_cg<MCAP, 8>), grid, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, P, (uint16_t*)C, counters, M, K, N, kper);
  else if (rs == 4) hipLaunchKernelGGL((gemv_opt_cg<MCAP, 4>), grid, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, P, (uint16_t*)C, counters, M, K, N, kper);
  else if (rs == 2) hipLaunchKernelGGL((gemv_opt_cg<MCAP, 2>), grid, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, P, (uint16_t*)C, counters, M, K, N, kper);
}

// ---------------- Round 3: LDS-staged A + persistent wave-aligned CTAs ----------------
// Each CTA (256 threads = 8 wave32 warps) cooperatively loads the A slice chunk
// into LDS once per K-chunk; all 8 warps read A from LDS while streaming W uint4
// from global. For lane L the global/LDS uint4 index sequence is
// i = vb + u*32 + L (u ascending, vb ascending by UB*32) == L, L+32, L+64, ... .
template <int MCAP, int CW, int UB>
__global__ void __launch_bounds__(256) gemv_opt_mk_lds(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C, int M, int K, int N) {
  constexpr int IW = UB * 32;  // uint4 indices per lane-chunk across warp
  __shared__ uint4 sa[MCAP][IW + 4];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  constexpr int GROUP = 8 * CW;
  const int groups_total = (N + GROUP - 1) / GROUP;
  const int vecN = K >> 3;
  const int tail0 = vecN << 3;
  const int rem = K - tail0;

  for (int g = blockIdx.x; g < groups_total; g += gridDim.x) {
    const int nb = g * GROUP + warp * CW;
    float acc[CW][MCAP][2];
#pragma unroll
    for (int c = 0; c < CW; ++c)
#pragma unroll
      for (int m = 0; m < MCAP; ++m) { acc[c][m][0] = 0.f; acc[c][m][1] = 0.f; }

    for (int vb = 0; vb < vecN; vb += IW) {
      const int cnt = (vecN - vb < IW) ? (vecN - vb) : IW;
#pragma unroll
      for (int m = 0; m < MCAP; ++m) {
        if (m < M) {
          for (int j = threadIdx.x; j < cnt; j += 256) {
            sa[m][j] = *reinterpret_cast<const uint4*>(A + (size_t)m * K + ((vb + j) << 3));
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int u = 0; u < UB; ++u) {
        const int i = vb + u * 32 + lane;
        if (i < vb + cnt) {
          const int kk = i << 3;
          V8 wv[CW], av;
#pragma unroll
          for (int c = 0; c < CW; ++c) {
            if (nb + c < N) wv[c].v = *reinterpret_cast<const uint4*>(W + (size_t)(nb + c) * K + kk);
          }
#pragma unroll
          for (int m = 0; m < MCAP; ++m) {
            if (m < M) {
              av.v = sa[m][u * 32 + lane];
#pragma unroll
              for (int c = 0; c < CW; ++c) {
                if (nb + c < N) fma_vec<MCAP>(wv[c], av, acc[c][m][0], acc[c][m][1]);
              }
            }
          }
        }
      }
      __syncthreads();
    }
    for (int i = lane; i < rem; i += 32) {
      const int kk = tail0 + i;
#pragma unroll
      for (int c = 0; c < CW; ++c) {
        if (nb + c < N) {
          const float wf = to_f(W[(size_t)(nb + c) * K + kk]);
#pragma unroll
          for (int m = 0; m < MCAP; ++m) acc[c][m][0] = fmaf(to_f(A[(size_t)m * K + kk]), wf, acc[c][m][0]);
        }
      }
    }
#pragma unroll
    for (int c = 0; c < CW; ++c) {
      const int n = nb + c;
      if (n < N) {
#pragma unroll
        for (int m = 0; m < MCAP; ++m) {
          if (m < M) {
            float v = acc[c][m][0] + acc[c][m][1];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
            if (lane == 0) C[(size_t)m * N + n] = from_f(v);
          }
        }
      }
    }
  }
}

template <int MCAP, int RS>
__global__ void __launch_bounds__(256) gemv_opt_cg_lds(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W,
    float* __restrict__ P, uint16_t* __restrict__ C,
    unsigned int* __restrict__ counters, int M, int K, int N, int kper) {
  constexpr int IW = 128;  // UB=4
  __shared__ uint4 sa[MCAP][IW + 4];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 8 + warp;
  const int z = blockIdx.z;
  const int k0 = z * kper;
  const bool cta_active = (((int)blockIdx.x * 8) < N) && (k0 < K);
  float acc[MCAP][2];
#pragma unroll
  for (int m = 0; m < MCAP; ++m) { acc[m][0] = 0.f; acc[m][1] = 0.f; }
  if (cta_active) {
    const int k1 = (k0 + kper < K) ? (k0 + kper) : K;
    const uint16_t* __restrict__ w = W + (size_t)(n < N ? n : N - 1) * K;
    const int count = k1 - k0;
    const int vecN = count >> 3;
    const int tail0 = k0 + (vecN << 3);
    const int rem = count - (vecN << 3);
    for (int vb = 0; vb < vecN; vb += IW) {
      const int cnt = (vecN - vb < IW) ? (vecN - vb) : IW;
#pragma unroll
      for (int m = 0; m < MCAP; ++m) {
        if (m < M) {
          for (int j = threadIdx.x; j < cnt; j += 256) {
            sa[m][j] = *reinterpret_cast<const uint4*>(A + (size_t)m * K + k0 + ((vb + j) << 3));
          }
        }
      }
      __syncthreads();
      if (n < N) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int i = vb + u * 32 + lane;
          if (i < vb + cnt) {
            const int kk = k0 + (i << 3);
            V8 wv, av;
            wv.v = *reinterpret_cast<const uint4*>(w + kk);
#pragma unroll
            for (int m = 0; m < MCAP; ++m) {
              if (m < M) {
                av.v = sa[m][u * 32 + lane];
                fma_vec<MCAP>(wv, av, acc[m][0], acc[m][1]);
              }
            }
          }
        }
      }
      __syncthreads();
    }
    if (n < N) {
      for (int i = lane; i < rem; i += 32) {
        const int kk = tail0 + i;
        const float wf = to_f(w[kk]);
#pragma unroll
        for (int m = 0; m < MCAP; ++m) acc[m][0] = fmaf(to_f(A[(size_t)m * K + kk]), wf, acc[m][0]);
      }
#pragma unroll
      for (int m = 0; m < MCAP; ++m) {
        if (m < M) {
          float v = acc[m][0] + acc[m][1];
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
          if (lane == 0) P[((size_t)z * M + m) * N + n] = v;
        }
      }
    }
  }
  __threadfence();
  __syncthreads();
  __shared__ bool isLast;
  if (threadIdx.x == 0) {
    unsigned int t = atomicAdd(counters + blockIdx.x, 1u);
    isLast = (t == (unsigned int)(RS - 1));
  }
  __syncthreads();
  if (isLast) {
    const int n0 = blockIdx.x * 8;
    const int cols = (N - n0 < 8) ? (N - n0) : 8;
    const int total = cols * M;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
      const int c = idx % cols;
      const int m = idx / cols;
      const int nn = n0 + c;
      float pv[RS];
#pragma unroll
      for (int zz = 0; zz < RS; ++zz) pv[zz] = P[((size_t)zz * M + m) * N + nn];
      float acc = 0.f;
#pragma unroll
      for (int zz = 0; zz < RS; ++zz) acc += pv[zz];
      C[(size_t)m * N + nn] = from_f(acc);
    }
    if (threadIdx.x == 0) counters[blockIdx.x] = 0u;
  }
}

template <int MCAP, int CW, int UB>
inline void launch_mk_lds(const uint16_t* A, const uint16_t* W, uint16_t* C,
                          int M, int K, int N, int cap, hipStream_t st) {
  constexpr int GROUP = 8 * CW;
  const int groups = (N + GROUP - 1) / GROUP;
  const int g = groups < cap ? groups : cap;
  dim3 grid((unsigned)g, 1, 1);
  hipLaunchKernelGGL((gemv_opt_mk_lds<MCAP, CW, UB>), grid, dim3(256), 0, st, A, W, C, M, K, N);
}

template <int MCAP>
inline void launch_cg_lds_rs(const void* A, const void* W, float* P, void* C, unsigned int* counters,
                             int M, int K, int N, int kper, int rs, hipStream_t st) {
  dim3 grid((unsigned)((N + 7) / 8), 1, (unsigned)rs);
  if (rs == 8) hipLaunchKernelGGL((gemv_opt_cg_lds<MCAP, 8>), grid, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (float*)P, (uint16_t*)C, counters, M, K, N, kper);
  else if (rs == 4) hipLaunchKernelGGL((gemv_opt_cg_lds<MCAP, 4>), grid, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (float*)P, (uint16_t*)C, counters, M, K, N, kper);
  else if (rs == 2) hipLaunchKernelGGL((gemv_opt_cg_lds<MCAP, 2>), grid, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (float*)P, (uint16_t*)C, counters, M, K, N, kper);
}

inline int run_opt_r3_kernel(const void* A, const void* W, void* C, void* scratch,
                             unsigned int* counters, int M, int K, int N, hipStream_t st, int mode) {
  const int s = q4gemvsk::plan_split(K, N);
  const int rs = q4gemvsk::real_split(K, s);
  const int kper = q4gemvsk::kper_for(K, s);
  float* P = (float*)scratch;
  if (M < 1 || M > 4) return -1;

  if (rs == 1) {
    dim3 grid1((unsigned)((N + 7) / 8), 1, 1);
    dim3 grid2((unsigned)((N + 15) / 16), 1, 1);
    // modes 1..5 reuse Round-1/2 kernels (kept above run_opt in file)
    if (mode == 1 || mode == 2 || mode == 3) {
      if (mode == 1) {
        if (M == 1) hipLaunchKernelGGL((gemv_opt_mk<1,1,4>), grid1, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else if (M == 2) hipLaunchKernelGGL((gemv_opt_mk<2,1,4>), grid1, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else if (M == 3) hipLaunchKernelGGL((gemv_opt_mk<3,1,4>), grid1, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else hipLaunchKernelGGL((gemv_opt_mk<4,1,4>), grid1, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
      } else if (mode == 2) {
        if (M == 1) hipLaunchKernelGGL((gemv_opt_mk<1,2,4>), grid2, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else if (M == 2) hipLaunchKernelGGL((gemv_opt_mk<2,2,4>), grid2, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else if (M == 3) hipLaunchKernelGGL((gemv_opt_mk<3,2,4>), grid2, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else hipLaunchKernelGGL((gemv_opt_mk<4,2,4>), grid2, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
      } else {
        dim3 grid4((unsigned)((N + 31) / 32), 1, 1);
        if (M == 1) hipLaunchKernelGGL((gemv_opt_mk<1,4,4>), grid4, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else if (M == 2) hipLaunchKernelGGL((gemv_opt_mk<2,4,4>), grid4, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else if (M == 3) hipLaunchKernelGGL((gemv_opt_mk<3,4,4>), grid4, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else hipLaunchKernelGGL((gemv_opt_mk<4,4,4>), grid4, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
      }
      return (int)hipGetLastError();
    }
    if (mode == 4 || mode == 5) {
      mode = (K >= 1024 ? 2 : 1);
      if (mode == 2) {
        if (M == 1) hipLaunchKernelGGL((gemv_opt_mk<1,2,4>), grid2, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else if (M == 2) hipLaunchKernelGGL((gemv_opt_mk<2,2,4>), grid2, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else if (M == 3) hipLaunchKernelGGL((gemv_opt_mk<3,2,4>), grid2, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else hipLaunchKernelGGL((gemv_opt_mk<4,2,4>), grid2, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
      } else {
        if (M == 1) hipLaunchKernelGGL((gemv_opt_mk<1,1,4>), grid1, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else if (M == 2) hipLaunchKernelGGL((gemv_opt_mk<2,1,4>), grid1, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else if (M == 3) hipLaunchKernelGGL((gemv_opt_mk<3,1,4>), grid1, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else hipLaunchKernelGGL((gemv_opt_mk<4,1,4>), grid1, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
      }
      return (int)hipGetLastError();
    }
    // LDS persistent modes 6..10
    if (mode == 6 || mode == 7 || mode == 8 || mode == 9 || mode == 10) {
      if (mode == 6) {
        if (M == 1) launch_mk_lds<1,1,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else if (M == 2) launch_mk_lds<2,1,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else if (M == 3) launch_mk_lds<3,1,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else launch_mk_lds<4,1,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
      } else if (mode == 7) {
        if (M == 1) launch_mk_lds<1,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else if (M == 2) launch_mk_lds<2,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else if (M == 3) launch_mk_lds<3,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else launch_mk_lds<4,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
      } else if (mode == 8) {
        if (M == 1) launch_mk_lds<1,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,320,st);
        else if (M == 2) launch_mk_lds<2,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,320,st);
        else if (M == 3) launch_mk_lds<3,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,320,st);
        else launch_mk_lds<4,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,320,st);
      } else if (mode == 9) {
        if (M == 1) launch_mk_lds<1,4,2>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else if (M == 2) launch_mk_lds<2,4,2>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else if (M == 3) launch_mk_lds<3,4,2>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else launch_mk_lds<4,4,2>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
      } else {
        if (M == 1) launch_mk_lds<1,4,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else if (M == 2) launch_mk_lds<2,4,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else if (M == 3) launch_mk_lds<3,4,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else launch_mk_lds<4,4,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
      }
      return (int)hipGetLastError();
    }
    // LDS non-persistent exact grid modes 11..13
    if (mode == 11 || mode == 12 || mode == 13) {
      const int cap = 1 << 30;
      if (mode == 11) {
        if (M == 1) launch_mk_lds<1,1,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
        else if (M == 2) launch_mk_lds<2,1,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
        else if (M == 3) launch_mk_lds<3,1,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
        else launch_mk_lds<4,1,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
      } else if (mode == 12) {
        if (M == 1) launch_mk_lds<1,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
        else if (M == 2) launch_mk_lds<2,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
        else if (M == 3) launch_mk_lds<3,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
        else launch_mk_lds<4,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
      } else {
        if (M == 1) launch_mk_lds<1,4,2>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
        else if (M == 2) launch_mk_lds<2,4,2>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
        else if (M == 3) launch_mk_lds<3,4,2>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
        else launch_mk_lds<4,4,2>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
      }
      return (int)hipGetLastError();
    }
    return -1;
  }

  // rs > 1 paths
  if (rs != 2 && rs != 4 && rs != 8) return -1;
  if (mode == 6 || mode == 7 || mode == 8 || mode == 9 || mode == 10 || mode == 11 || mode == 12 || mode == 13) {
    if (M == 1) launch_cg_lds_rs<1>(A, W, P, C, counters, M, K, N, kper, rs, st);
    else if (M == 2) launch_cg_lds_rs<2>(A, W, P, C, counters, M, K, N, kper, rs, st);
    else if (M == 3) launch_cg_lds_rs<3>(A, W, P, C, counters, M, K, N, kper, rs, st);
    else launch_cg_lds_rs<4>(A, W, P, C, counters, M, K, N, kper, rs, st);
    return (int)hipGetLastError();
  }
  // modes 1..5 all use cg_opt in round 1/2
  if (M == 1) launch_cg_rs<1>(A, W, P, C, counters, M, K, N, kper, rs, st);
  else if (M == 2) launch_cg_rs<2>(A, W, P, C, counters, M, K, N, kper, rs, st);
  else if (M == 3) launch_cg_rs<3>(A, W, P, C, counters, M, K, N, kper, rs, st);
  else launch_cg_rs<4>(A, W, P, C, counters, M, K, N, kper, rs, st);
  return (int)hipGetLastError();
}

struct OptTableEnt { int K, N, rs, mode; };
inline int lookup_table_mode(int K, int N, int rs) {
  static OptTableEnt ents[64];
  static int cnt = -1;
  if (cnt < 0) {
    cnt = 0;
    const char* s = getenv("Q4_GEMV_OPT_TABLE");
    if (s) {
      const char* p = s;
      while (*p && cnt < 64) {
        int k = 0, n = 0, r = 0, m = 0, adv = 0;
        if (sscanf(p, "%d,%d,%d:%d%n", &k, &n, &r, &m, &adv) == 4) {
          ents[cnt].K = k; ents[cnt].N = n; ents[cnt].rs = r; ents[cnt].mode = m;
          cnt++;
          p += adv;
          while (*p == ';' || *p == ',' || *p == ' ') p++;
        } else break;
      }
    }
  }
  for (int i = 0; i < cnt; ++i) {
    if (ents[i].K == K && ents[i].N == N && ents[i].rs == rs) {
      int m = ents[i].mode;
      return (m >= 1 && m <= 13) ? m : 4;
    }
  }
  return (K >= 1024 ? 2 : 1);  // default = mode4 policy
}

inline int run_opt(const void* A, const void* W, void* C, void* scratch, unsigned int* counters,
                   int M, int K, int N, hipStream_t st, int mode) {
  if (mode == 14) {
    const int s = q4gemvsk::plan_split(K, N);
    const int rs = q4gemvsk::real_split(K, s);
    mode = lookup_table_mode(K, N, rs);
  }
  return run_opt_r3_kernel(A, W, C, scratch, counters, M, K, N, st, mode);
}

}  // namespace q4gemvopt

extern "C" {

int q4_opt_gemv_cg_mode(const void* A, const void* W, void* C, void* scratch,
                        unsigned int* counters, int M, int K, int N, int mode, hipStream_t st) {
  if (mode == 0 || M < 1 || M > 16) {
    return q4_gemv_bf16_nt_splitk_fused_cg_orig(A, W, C, scratch, counters, M, K, N, st);
  }
  int rc = q4gemvopt::run_opt(A, W, C, scratch, counters, M, K, N, st, mode);
  if (rc != 0) {
    return q4_gemv_bf16_nt_splitk_fused_cg_orig(A, W, C, scratch, counters, M, K, N, st);
  }
  return rc;
}

int q4_gemv_bf16_nt_splitk_fused_cg(const void* A, const void* W, void* C,
                                    void* scratch, unsigned int* counters,
                                    int M, int K, int N, hipStream_t st) {
  if (M < 1 || M > 16 || K < 8 || N < 1) return -4;
  if (!scratch || !counters) return -5;
  const char* e = getenv("Q4_GEMV_OPT_MODE");
  int mode = e ? atoi(e) : 0;
  static int logged_once = 0; if (!logged_once) { logged_once = 1; const char* tt = getenv("Q4_GEMV_OPT_TABLE"); fprintf(stderr, "[gemv_opt_r3] pid=%d first_call mode=%d table=%s\n", (int)getpid(), mode, tt ? tt : "(null)"); fflush(stderr); }
  return q4_opt_gemv_cg_mode(A, W, C, scratch, counters, M, K, N, mode, st);
}

}  // extern "C"
