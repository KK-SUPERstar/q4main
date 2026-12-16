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
template <int MCAP>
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
      C[(size_t)m * N + nn] = from_f(acc);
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
template <int MCAP>
inline void launch_fused_cg(const void* A, const void* W, float* P, void* C,
                            unsigned int* counters, int M, int K, int N, int kper,
                            int rs, hipStream_t st) {
  dim3 grid((unsigned)((N + 7) / 8), 1, (unsigned)rs);
  if (rs == 1) {
    hipLaunchKernelGGL((gemv_nt_splitk_mk<MCAP, true>), grid, dim3(256), 0, st,
                       (const uint16_t*)A, (const uint16_t*)W, P,
                       (uint16_t*)C, M, K, N, kper);
  } else {
    hipLaunchKernelGGL((gemv_nt_splitk_fused_cg<MCAP>), grid, dim3(256), 0, st,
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
int q4_gemv_bf16_nt_splitk_fused_cg(const void* A, const void* W, void* C,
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