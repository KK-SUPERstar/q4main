// q4_moe_bf16_grouped_indirect.hip — R06 生产接线增强：expert-id 间接索引 + SwiGLU 单输入 down
//
// 背景（生产接线数学建模，2026-12-11 接管轮）：
//   生产 MoE 权重布局 w13 [E_pool, N1, K]、w2 [E_pool, N2, K2]，
//   N1=2*K2, N2=K；每 token 路由 topk_ids [E=8]（本地专家 id）。
//   旧 grouped 内核要求 W/X/Y 按 topk 顺序物理重排（gather），重排要么
//   1.28 GiB/step 额外权重拷贝流量（不可接受，Roofline 否决），要么专家循环。
//   本文件用 expert_ids[e] 在内核内做间接索引：权重零拷贝，每 expert 一次 CTA。
//
// 数学等价性（与直接 grouped 版逐位同构）：
//   H[e,m,n] = Σ_k W13[expert_ids[e], n, k]·x[m,k]
//   down: Y[e,m,n] = Σ_k bf16(silu(H[e,m,k])·H[e,m,K2+k])·W2[eid,n,k]
//   W13 的前/后 K2 行分别为 gate/up；中间乘积保留生产 BF16 RNE。
//
// 发射预算（单 token decode M=1，每层 MoE）：
//   up_gate: 1 次（silu=0 纯 GEMM，h=gate+up 拼接）→ down: 1 次（内部 SwiGLU）
//   合计 2 次自定义发射（旧路径 4 GEMM + 2 elementwise = 6）。
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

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

namespace q4moei {

// 间接索引 grouped GEMM：CTA (e, row-block) 经 expert_ids[e] 定位权重。
// expert_ids: [E] uint32；越界 id 在设备端安全写 0，不读越界权重。
template <int M, int ROWS, bool SILU>
__global__ void moe_grouped_bf16_indirect_k(const uint16_t* __restrict__ W,
                                            const uint16_t* __restrict__ X,
                                            uint16_t* __restrict__ Y,
                                            const uint32_t* __restrict__ expert_ids,
                                            int N, int K, int pool) {
  constexpr int TPR = 256 / ROWS;
  constexpr int WPR = TPR / 32;
  const int nrb = (N + ROWS - 1) / ROWS;
  const int e = blockIdx.x / nrb;
  const int rb = blockIdx.x - e * nrb;
  const int sub = threadIdx.x & (TPR - 1);
  const int rr = threadIdx.x / TPR;
  const int row = rb * ROWS + rr;
  const int nvec = K >> 3;
  const uint32_t eid = expert_ids[e];

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  __shared__ float red[ROWS][WPR][M];
  if (row < N && eid < (uint32_t)pool) {
    const uint4* __restrict__ wr =
        reinterpret_cast<const uint4*>(W) + ((size_t)eid * N + row) * nvec;
    // One token batch is broadcast to all routed experts.
    const uint4* __restrict__ xr = reinterpret_cast<const uint4*>(X);
    for (int i = sub; i < nvec; i += TPR) {
      const uint4 w = wr[i];
      const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 xv = xr[(size_t)m * nvec + i];
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(&xv);
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j)
          a = fmaf(q4bf::to_f(wp[j]), q4bf::to_f(xp[j]), a);
        acc[m] += a;
      }
    }
  }

#pragma unroll
  for (int m = 0; m < M; ++m) {
    float a = acc[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_down(a, off, 32);
    acc[m] = a;
  }
  if ((threadIdx.x & 31) == 0) {
#pragma unroll
    for (int m = 0; m < M; ++m) red[rr][sub >> 5][m] = acc[m];
  }
  __syncthreads();
  if (sub == 0 && row < N) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      if (eid >= (uint32_t)pool) {
        Y[((size_t)e * M + m) * N + row] = 0;
        continue;
      }
      float s = red[rr][0][m];
#pragma unroll
      for (int w = 1; w < WPR; ++w) s += red[rr][w][m];
      if (SILU) s = s / (1.f + __expf(-s));
      Y[((size_t)e * M + m) * N + row] = q4bf::from_f(s);
    }
  }
}

// H [E,M,2*K] contains separate gate/up halves. Consume BF16 SwiGLU in registers.
template <int M, int ROWS>
__global__ void moe_down_swiglu_h_k(const uint16_t* __restrict__ H,
                                    const uint16_t* __restrict__ W,
                                    uint16_t* __restrict__ Y,
                                    const uint32_t* __restrict__ expert_ids,
                                    int N, int K, int pool) {
  constexpr int TPR = 256 / ROWS;
  constexpr int WPR = TPR / 32;
  const int nrb = (N + ROWS - 1) / ROWS;
  const int e = blockIdx.x / nrb;
  const int rb = blockIdx.x - e * nrb;
  const int sub = threadIdx.x & (TPR - 1);
  const int rr = threadIdx.x / TPR;
  const int row = rb * ROWS + rr;
  const int nvec = K >> 3;
  const uint32_t eid = expert_ids[e];

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  __shared__ float red[ROWS][WPR][M];
  if (row < N && eid < (uint32_t)pool) {
    const uint4* __restrict__ wr =
        reinterpret_cast<const uint4*>(W) + ((size_t)eid * N + row) * nvec;
    const uint4* __restrict__ hr =
        reinterpret_cast<const uint4*>(H) + (size_t)e * M * (2 * nvec);
    for (int i = sub; i < nvec; i += TPR) {
      const uint4 w = wr[i];
      const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 gv = hr[(size_t)m * (2 * nvec) + i];
        const uint4 uv = hr[(size_t)m * (2 * nvec) + nvec + i];
        const uint16_t* gp = reinterpret_cast<const uint16_t*>(&gv);
        const uint16_t* up = reinterpret_cast<const uint16_t*>(&uv);
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float g = q4bf::to_f(gp[j]);
          const float u = q4bf::to_f(up[j]);
          const float gu = q4bf::to_f(q4bf::from_f(g / (1.f + __expf(-g)) * u));
          a = fmaf(gu, q4bf::to_f(wp[j]), a);
        }
        acc[m] += a;
      }
    }
  }

#pragma unroll
  for (int m = 0; m < M; ++m) {
    float a = acc[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_down(a, off, 32);
    acc[m] = a;
  }
  if ((threadIdx.x & 31) == 0) {
#pragma unroll
    for (int m = 0; m < M; ++m) red[rr][sub >> 5][m] = acc[m];
  }
  __syncthreads();
  if (sub == 0 && row < N) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      if (eid >= (uint32_t)pool) {
        Y[((size_t)e * M + m) * N + row] = 0;
        continue;
      }
      float s = red[rr][0][m];
#pragma unroll
      for (int w = 1; w < WPR; ++w) s += red[rr][w][m];
      Y[((size_t)e * M + m) * N + row] = q4bf::from_f(s);
    }
  }
}

template <bool SILU>
int launch_grouped_indirect(const void* W, const void* X, void* Y,
                            const void* expert_ids, int E, int N, int K, int M,
                            int rows, int pool, hipStream_t st) {
  if (E < 1 || N < 1 || K < 1 || (K & 7) || (M < 1 || M > 8) || pool < 1 ||
      pool > 1u << 31)
    return -4;
  const int nrb = (rows == 4) ? (N + 3) / 4 : N;
  dim3 grid((unsigned)(E * nrb));
  const uint16_t* w = (const uint16_t*)W;
  const uint16_t* x = (const uint16_t*)X;
  uint16_t* y = (uint16_t*)Y;
  const uint32_t* eid = (const uint32_t*)expert_ids;
  if (rows == 4) {
    switch (M) {
      case 1: moe_grouped_bf16_indirect_k<1, 4, SILU><<<grid, 256, 0, st>>>(w, x, y, eid, N, K, pool); break;
      case 2: moe_grouped_bf16_indirect_k<2, 4, SILU><<<grid, 256, 0, st>>>(w, x, y, eid, N, K, pool); break;
      case 4: moe_grouped_bf16_indirect_k<4, 4, SILU><<<grid, 256, 0, st>>>(w, x, y, eid, N, K, pool); break;
      default: moe_grouped_bf16_indirect_k<8, 4, SILU><<<grid, 256, 0, st>>>(w, x, y, eid, N, K, pool); break;
    }
  } else {
    switch (M) {
      case 1: moe_grouped_bf16_indirect_k<1, 1, SILU><<<grid, 256, 0, st>>>(w, x, y, eid, N, K, pool); break;
      case 2: moe_grouped_bf16_indirect_k<2, 1, SILU><<<grid, 256, 0, st>>>(w, x, y, eid, N, K, pool); break;
      case 4: moe_grouped_bf16_indirect_k<4, 1, SILU><<<grid, 256, 0, st>>>(w, x, y, eid, N, K, pool); break;
      default: moe_grouped_bf16_indirect_k<8, 1, SILU><<<grid, 256, 0, st>>>(w, x, y, eid, N, K, pool); break;
    }
  }
  return (int)hipGetLastError();
}

int launch_down_swiglu_h(const void* H, const void* W, void* Y,
                         const void* expert_ids, int E, int N, int K, int M,
                         int rows, int pool, hipStream_t st) {
  if (E < 1 || N < 1 || K < 1 || (K & 7) || (M < 1 || M > 8) || pool < 1 ||
      pool > 1u << 31)
    return -4;
  const int nrb = (rows == 4) ? (N + 3) / 4 : N;
  dim3 grid((unsigned)(E * nrb));
  const uint16_t* h = (const uint16_t*)H;
  const uint16_t* w = (const uint16_t*)W;
  uint16_t* y = (uint16_t*)Y;
  const uint32_t* eid = (const uint32_t*)expert_ids;
  if (rows == 4) {
    switch (M) {
      case 1: moe_down_swiglu_h_k<1, 4><<<grid, 256, 0, st>>>(h, w, y, eid, N, K, pool); break;
      case 2: moe_down_swiglu_h_k<2, 4><<<grid, 256, 0, st>>>(h, w, y, eid, N, K, pool); break;
      case 4: moe_down_swiglu_h_k<4, 4><<<grid, 256, 0, st>>>(h, w, y, eid, N, K, pool); break;
      default: moe_down_swiglu_h_k<8, 4><<<grid, 256, 0, st>>>(h, w, y, eid, N, K, pool); break;
    }
  } else {
    switch (M) {
      case 1: moe_down_swiglu_h_k<1, 1><<<grid, 256, 0, st>>>(h, w, y, eid, N, K, pool); break;
      case 2: moe_down_swiglu_h_k<2, 1><<<grid, 256, 0, st>>>(h, w, y, eid, N, K, pool); break;
      case 4: moe_down_swiglu_h_k<4, 1><<<grid, 256, 0, st>>>(h, w, y, eid, N, K, pool); break;
      default: moe_down_swiglu_h_k<8, 1><<<grid, 256, 0, st>>>(h, w, y, eid, N, K, pool); break;
    }
  }
  return (int)hipGetLastError();
}

}  // namespace q4moei

extern "C" {

int q4_moe_candidate_abi_version() { return 2; }

// 间接索引版：W/X/Y 为本地专家池分组布局；expert_ids [E] uint32 本地专家 id。
int q4_moe_grouped_bf16_indirect(const void* W, const void* X, void* Y,
                                 const void* expert_ids, int E, int N, int K,
                                 int M, int rows, int pool, hipStream_t st) {
  return q4moei::launch_grouped_indirect<false>(W, X, Y, expert_ids, E, N, K,
                                                M, rows, pool, st);
}

// down 单输入 SwiGLU 变体：h 为 up_gate 输出 [E,M,K]，内部 silu(h)·h 消费。
int q4_moe_down_swiglu_h(const void* H, const void* W, void* Y,
                         const void* expert_ids, int E, int N, int K, int M,
                         int rows, int pool, hipStream_t st) {
  return q4moei::launch_down_swiglu_h(H, W, Y, expert_ids, E, N, K, M, rows,
                                      pool, st);
}

}  // extern "C"

// ============================================================================
// R23 slot 直索引变体（2026-12-16）
//
// 背景：R16/R22 的 M 模板内核在一个专家槽 CTA 内对全部 m 行做 FMA，但槽
// e=m0*E+j 实际只消费第 m0 行；M=3 时 96 个 (槽,行) 组合仅 24 个有效。
// R22 的 per-token M=1 分派消除了空算，但 launch 数随 M 线性增长（M=3 时
// up/down 各 3 次）。
//
// 本变体把槽位展平为 s=m*topk+j（与 Python topk_ids.reshape(-1) 同序），
// 每个 CTA 只计算该槽所属 token m=s/topk 的一行：
//   grid = S*nrb，S=M*E；up_gate/down 各 1 次 launch，与 M 无关；
//   H/Y 布局为 [S, ...]，不再有 m_pad 填充维。
// 数学与 indirect 内核的有效行完全同构（相同 W/X 行、相同归约树、BF16 RNE）。
// ============================================================================

namespace q4moe_slot {

template <int ROWS>
__global__ void moe_slot_up_k(const uint16_t* __restrict__ W,
                             const uint16_t* __restrict__ X,
                             uint16_t* __restrict__ H,
                             const uint32_t* __restrict__ expert_ids,
                             int S, int topk, int N, int K, int pool) {
  constexpr int TPR = 256 / ROWS;
  constexpr int WPR = TPR / 32;
  const int nrb = (N + ROWS - 1) / ROWS;
  const int s = blockIdx.x / nrb;
  const int rb = blockIdx.x - s * nrb;
  const int sub = threadIdx.x & (TPR - 1);
  const int rr = threadIdx.x / TPR;
  const int row = rb * ROWS + rr;
  const int nvec = K >> 3;
  const uint32_t eid = expert_ids[s];
  const int m = s / topk;

  float acc = 0.f;
  __shared__ float red[ROWS][WPR];
  if (row < N && eid < (uint32_t)pool) {
    const uint4* __restrict__ wr =
        reinterpret_cast<const uint4*>(W) + ((size_t)eid * N + row) * nvec;
    const uint4* __restrict__ xr =
        reinterpret_cast<const uint4*>(X) + (size_t)m * nvec;
    for (int i = sub; i < nvec; i += TPR) {
      const uint4 w = wr[i];
      const uint4 xv = xr[i];
      const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w);
      const uint16_t* xp = reinterpret_cast<const uint16_t*>(&xv);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        acc = fmaf(q4bf::to_f(wp[j]), q4bf::to_f(xp[j]), acc);
    }
  }

  float a = acc;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) a += __shfl_down(a, off, 32);
  if ((threadIdx.x & 31) == 0) red[rr][sub >> 5] = a;
  __syncthreads();
  if (sub == 0 && row < N) {
    if (eid >= (uint32_t)pool) {
      H[(size_t)s * N + row] = 0;
      return;
    }
    float v = red[rr][0];
#pragma unroll
    for (int w = 1; w < WPR; ++w) v += red[rr][w];
    H[(size_t)s * N + row] = q4bf::from_f(v);
  }
}

template <int ROWS>
__global__ void moe_slot_down_k(const uint16_t* __restrict__ H,
                               const uint16_t* __restrict__ W,
                               uint16_t* __restrict__ Y,
                               const uint32_t* __restrict__ expert_ids,
                               int S, int topk, int N, int K, int pool) {
  constexpr int TPR = 256 / ROWS;
  constexpr int WPR = TPR / 32;
  const int nrb = (N + ROWS - 1) / ROWS;
  const int s = blockIdx.x / nrb;
  const int rb = blockIdx.x - s * nrb;
  const int sub = threadIdx.x & (TPR - 1);
  const int rr = threadIdx.x / TPR;
  const int row = rb * ROWS + rr;
  const int nvec = K >> 3;
  const uint32_t eid = expert_ids[s];

  float acc = 0.f;
  __shared__ float red[ROWS][WPR];
  if (row < N && eid < (uint32_t)pool) {
    const uint4* __restrict__ wr =
        reinterpret_cast<const uint4*>(W) + ((size_t)eid * N + row) * nvec;
    const uint4* __restrict__ hr =
        reinterpret_cast<const uint4*>(H) + (size_t)s * (2 * nvec);
    for (int i = sub; i < nvec; i += TPR) {
      const uint4 w = wr[i];
      const uint4 gv = hr[i];
      const uint4 uv = hr[nvec + i];
      const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w);
      const uint16_t* gp = reinterpret_cast<const uint16_t*>(&gv);
      const uint16_t* up = reinterpret_cast<const uint16_t*>(&uv);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float g = q4bf::to_f(gp[j]);
        const float u = q4bf::to_f(up[j]);
        const float gu = q4bf::to_f(q4bf::from_f(g / (1.f + __expf(-g)) * u));
        acc = fmaf(gu, q4bf::to_f(wp[j]), acc);
      }
    }
  }

  float a = acc;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) a += __shfl_down(a, off, 32);
  if ((threadIdx.x & 31) == 0) red[rr][sub >> 5] = a;
  __syncthreads();
  if (sub == 0 && row < N) {
    if (eid >= (uint32_t)pool) {
      Y[(size_t)s * N + row] = 0;
      return;
    }
    float v = red[rr][0];
#pragma unroll
    for (int w = 1; w < WPR; ++w) v += red[rr][w];
    Y[(size_t)s * N + row] = q4bf::from_f(v);
  }
}

static int slot_nrb(int N, int rows) { return (rows == 4) ? (N + 3) / 4 : N; }

int launch_slot_up(const void* W, const void* X, void* H,
                   const void* expert_ids, int S, int topk, int N, int K,
                   int rows, int pool, hipStream_t st) {
  if (S < 1 || topk < 1 || N < 1 || K < 1 || (K & 7) || pool < 1) return -4;
  const int nrb = slot_nrb(N, rows);
  dim3 grid((unsigned)(S * nrb));
  const uint16_t* w = (const uint16_t*)W;
  const uint16_t* x = (const uint16_t*)X;
  uint16_t* h = (uint16_t*)H;
  const uint32_t* eid = (const uint32_t*)expert_ids;
  if (rows == 4)
    moe_slot_up_k<4><<<grid, 256, 0, st>>>(w, x, h, eid, S, topk, N, K, pool);
  else
    moe_slot_up_k<1><<<grid, 256, 0, st>>>(w, x, h, eid, S, topk, N, K, pool);
  return (int)hipGetLastError();
}

int launch_slot_down(const void* H, const void* W, void* Y,
                     const void* expert_ids, int S, int topk, int N, int K,
                     int rows, int pool, hipStream_t st) {
  if (S < 1 || topk < 1 || N < 1 || K < 1 || (K & 7) || pool < 1) return -4;
  const int nrb = slot_nrb(N, rows);
  dim3 grid((unsigned)(S * nrb));
  const uint16_t* h = (const uint16_t*)H;
  const uint16_t* w = (const uint16_t*)W;
  uint16_t* y = (uint16_t*)Y;
  const uint32_t* eid = (const uint32_t*)expert_ids;
  if (rows == 4)
    moe_slot_down_k<4><<<grid, 256, 0, st>>>(h, w, y, eid, S, topk, N, K, pool);
  else
    moe_slot_down_k<1><<<grid, 256, 0, st>>>(h, w, y, eid, S, topk, N, K, pool);
  return (int)hipGetLastError();
}

}  // namespace q4moe_slot

extern "C" {

// R23 slot 直索引：S=M*topk 个展平专家槽；expert_ids [S] uint32；
// topk 用于由 s/topk 还原 token 行。H/Y 为 [S,N] 连续布局。
int q4_moe_slots_bf16_up(const void* W, const void* X, void* H,
                         const void* expert_ids, int S, int topk, int N, int K,
                         int rows, int pool, hipStream_t st) {
  return q4moe_slot::launch_slot_up(W, X, H, expert_ids, S, topk, N, K, rows,
                                    pool, st);
}

int q4_moe_slots_bf16_down(const void* H, const void* W, void* Y,
                           const void* expert_ids, int S, int topk, int N,
                           int K, int rows, int pool, hipStream_t st) {
  return q4moe_slot::launch_slot_down(H, W, Y, expert_ids, S, topk, N, K, rows,
                                      pool, st);
}

}  // extern "C"
