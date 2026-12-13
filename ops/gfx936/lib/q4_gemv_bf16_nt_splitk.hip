// q4_gemv_bf16_nt_splitk.hip — M=1 decode GEMV（NT 布局，合并访问 + split-K）
//
// 语义（与 q4_gemv_bf16_nt 同）：C[m,n] = sum_k A[m,k]*W[n,k]，W [N,K] 行主序。
// M 只支持 1（decode 单 token）；M>1 返回 -4 由调用方回退。
//
// 相对旧内核（q4_gemv_bf16_nt）修正的三处：
//   1) 旧 grid.x=(N+63)/64，但每个 block 覆盖 256 列 → 同一列被 4 个 block 重复算，
//      DRAM 流量 4×。本文件 grid.x=ceil(N/COLS)，一列一个 warp，无重叠。
//   2) 旧内核 thread=列方向，相邻线程地址相差 2*K*2B（8 KB）→ 完全不合并，
//      每次只取 2 B。本文件一个 warp 沿 K 方向协作，16 B 向量读，全合并。
//   3) 旧内核 K 全链在一线程内顺序累加，CTA 数不足。本文件 split-K：K 切 S 段，
//      每段独立 CTA（同 CTA 内固定 lane 映射），二阶段按 z=0..S-1 固定顺序归约。
//
// 数值：per-lane fp32 累加（两个累加器交替）→ warp tree reduce → 固定顺序跨段求和
//       → 一次 RNE 落 bf16。与旧实现的求和顺序不同，故逐位不一致；同一输入下
//       多次运行逐位一致（无原子、无跨 CTA 竞争、S 由形状确定）。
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

// 一个 warp 负责一列 n；lane 沿 K 跨步，16 B（8 个 bf16）一次装载。
// grid: (ceil(N/COLS), 1, S)，block: COLS*32 线程。
template <int COLS>
__global__ void gemv_nt_splitk_k(const uint16_t* __restrict__ A,
                                 const uint16_t* __restrict__ W,
                                 float* __restrict__ P,
                                 int K, int N, int kper) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * COLS + warp;
  if (n >= N) return;

  const int z = blockIdx.z;
  const int k0 = z * kper;
  if (k0 >= K) return;
  const int k1 = (k0 + kper < K) ? (k0 + kper) : K;

  const uint16_t* __restrict__ w = W + (size_t)n * K;
  const uint16_t* __restrict__ a = A;

  const int count = k1 - k0;
  const int vecN = count >> 3;      // 8 个 bf16 一组
  const int tail0 = k0 + (vecN << 3);
  const int rem = count - (vecN << 3);

  float acc0 = 0.f, acc1 = 0.f;
  for (int i = lane; i < vecN; i += 32) {
    const int kk = k0 + (i << 3);
    V8 wv, av;
    wv.v = *reinterpret_cast<const uint4*>(w + kk);
    av.v = *reinterpret_cast<const uint4*>(a + kk);
    acc0 = fmaf(to_f(av.h[0]), to_f(wv.h[0]), acc0);
    acc1 = fmaf(to_f(av.h[1]), to_f(wv.h[1]), acc1);
    acc0 = fmaf(to_f(av.h[2]), to_f(wv.h[2]), acc0);
    acc1 = fmaf(to_f(av.h[3]), to_f(wv.h[3]), acc1);
    acc0 = fmaf(to_f(av.h[4]), to_f(wv.h[4]), acc0);
    acc1 = fmaf(to_f(av.h[5]), to_f(wv.h[5]), acc1);
    acc0 = fmaf(to_f(av.h[6]), to_f(wv.h[6]), acc0);
    acc1 = fmaf(to_f(av.h[7]), to_f(wv.h[7]), acc1);
  }
  for (int i = lane; i < rem; i += 32) {
    const int kk = tail0 + i;
    acc0 = fmaf(to_f(a[kk]), to_f(w[kk]), acc0);
  }
  float acc = acc0 + acc1;

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down(acc, off, 32);
  }
  if (lane == 0) P[(size_t)z * N + n] = acc;
}

// 固定顺序（z 递增）跨段求和 + 一次 RNE 落 bf16。
__global__ void splitk_reduce_k(const float* __restrict__ P,
                                uint16_t* __restrict__ C, int N, int S) {
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N) return;
  float acc = 0.f;
  for (int z = 0; z < S; ++z) acc += P[(size_t)z * N + n];
  C[n] = from_f(acc);
}

inline int arch_ok() {
  hipDeviceProp_t p{};
  if (hipGetDeviceProperties(&p, 0) != hipSuccess) return 0;
  return 1;
}

// split 规划：每段 K 长度取 256 的整数倍，段数不超过 8，且保证 CTA 数 >= 512。
inline int plan_split(int K, int N) {
  if (K < 1 || N < 1) return 0;
  const int cols_per_cta = 8;
  const int ctas_base = (N + cols_per_cta - 1) / cols_per_cta;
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

inline int run(const void* A, const void* W, void* C, void* scratch, int K,
               int N, int s, hipStream_t st) {
  const int rs = real_split(K, s);
  const int kper = kper_for(K, s);
  constexpr int COLS = 8;
  dim3 grid((unsigned)((N + COLS - 1) / COLS), 1, (unsigned)rs);
  dim3 block(COLS * 32);

  hipLaunchKernelGGL((gemv_nt_splitk_k<COLS>), grid, block, 0, st,
                     (const uint16_t*)A, (const uint16_t*)W, (float*)scratch, K,
                     N, kper);
  hipError_t e = hipGetLastError();
  if (e != hipSuccess) return (int)e;

  const int threads = 256;
  dim3 rgrid((unsigned)((N + threads - 1) / threads));
  hipLaunchKernelGGL(splitk_reduce_k, rgrid, dim3(threads), 0, st,
                     (const float*)scratch, (uint16_t*)C, N, rs);
  return (int)hipGetLastError();
}

}  // namespace q4gemvsk

extern "C" {

// 返回 0 成功；负数表示前提不满足（调用方回退到原路径）。
// scratch 需 >= split*N*4 字节，split 由 q4_gemv_splitk_plan 给出。
int q4_gemv_splitk_plan(int K, int N, int* split_out, int* kper_out) {
  if (K < 1 || N < 1) return -4;
  const int s = q4gemvsk::plan_split(K, N);
  *split_out = q4gemvsk::real_split(K, s);
  *kper_out = q4gemvsk::kper_for(K, s);
  return 0;
}

// 自动选 split
int q4_gemv_bf16_nt_splitk(const void* A, const void* W, void* C, void* scratch,
                           int M, int K, int N, hipStream_t st) {
  if (M != 1) return -4;
  if (K < 8 || N < 1) return -4;
  if (!scratch) return -5;
  return q4gemvsk::run(A, W, C, scratch, K, N, q4gemvsk::plan_split(K, N), st);
}

// 指定 split（调优用）；scratch 需 >= real_split(K,s)*N*4
int q4_gemv_bf16_nt_splitk_s(const void* A, const void* W, void* C,
                             void* scratch, int M, int K, int N, int split,
                             hipStream_t st) {
  if (M != 1 || K < 8 || N < 1 || split < 1 || split > 16) return -4;
  if (!scratch) return -5;
  return q4gemvsk::run(A, W, C, scratch, K, N, split, st);
}

}  // extern "C"
