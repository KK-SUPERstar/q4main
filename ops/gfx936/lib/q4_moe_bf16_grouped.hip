// q4_moe_bf16_grouped.hip — decode 路径 BF16 MoE Grouped GEMM（R06）
//
// 背景（acceptance/perfsim/b13_search.py + b13_moe_dtype_audit.md）：
//   T3 BoltOPs 官方锚点（106µs@M=4）是 INT8 权重 + BF16 激活的实测，按用户口径
//   "INT8 不得当 BF16 实测"，只能作旁证。T1_dumma 此前只有 FP16 旧内核
//   （ops/gfx906/moe/moe_grouped.hip），无 BF16 生产实现。本文件补齐 BF16 版本。
//
// 生产形状（config text_config）：hidden 2048，E256 top8，moe_intermediate 512。
//   每个被路由到的专家 FFN：
//     gate/up 合并：W1 [1024, 2048]（gate 512 行 + up 512 行拼接），X [1, 2048]
//                   → [1, 1024]，逐元素 SiLU 后进入 down；
//     down：       W2 [2048, 512]，X [1, 512] → [1, 2048]。
//   grouped 布局：W [E, N, K]、X [E, M, K]、Y [E, M, N]，E=8（每 token top-8）。
//
// 数学正确性（与旧 FP16 版同构，仅 dtype 变更 + SILU epilogue）：
//   y[e,m,n] = Σ_k w[e,n,k]·x[e,m,k]        （bf16 输入 RNE 还原 fp32，fp32 累加）
//   SILU 时 y = y·σ(y)；存储 bf16（RNE）。
//   累加顺序与 CPU 参考不同，差分容差 2.5e-3；分组等价性由布局恒等式保证。
//
// 字节流口径：MoE 权重流 = 专家 960 MiB/卡/step（60 GiB/2 卡/256 专家 × top8），
//   weight_audit.json 已闭合；本内核不改变字节数，只改变字节流上的算术 dtype
//   与发射次数（每层 MoE 由 4 次 GEMM+2 次 elementwise 压到 2 次 grouped GEMM）。
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

// 与 q4_hc_gemv.hip 同源：不用 __hip_bfloat16，显式 uint16_t + RNE，语义逐位可复现。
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

namespace q4moe {

// 一个 CTA 负责一个 expert 的 ROWS 行（row-block），256 线程 = ROWS × TPR。
// TPR=256/ROWS，TPR 内按 uint4（8×bf16）向量化扫 K。要求 K % 8 == 0。
// 行内跨 warp 归约走 shared（red），行结果由每行 sub==0 线程写出 + 可选 SILU。
template <int M, int ROWS, bool SILU>
__global__ void moe_grouped_bf16_k(const uint16_t* __restrict__ W,
                                   const uint16_t* __restrict__ X,
                                   uint16_t* __restrict__ Y, int N, int K) {
  constexpr int TPR = 256 / ROWS;
  constexpr int WPR = TPR / 32;
  const int nrb = (N + ROWS - 1) / ROWS;
  const int e = blockIdx.x / nrb;
  const int rb = blockIdx.x - e * nrb;
  const int sub = threadIdx.x & (TPR - 1);
  const int rr = threadIdx.x / TPR;
  const int row = rb * ROWS + rr;
  const int nvec = K >> 3;

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  __shared__ float red[ROWS][WPR][M];
  if (row < N) {
    const uint4* __restrict__ wr =
        reinterpret_cast<const uint4*>(W) + ((size_t)e * N + row) * nvec;
    const uint4* __restrict__ xr =
        reinterpret_cast<const uint4*>(X) + (size_t)e * M * nvec;
    for (int i = sub; i < nvec; i += TPR) {
      const uint4 w = wr[i];
      const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w);  // 8×bf16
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
      float s = red[rr][0][m];
#pragma unroll
      for (int w = 1; w < WPR; ++w) s += red[rr][w][m];
      if (SILU) s = s / (1.f + __expf(-s));
      Y[((size_t)e * M + m) * N + row] = q4bf::from_f(s);
    }
  }
}

template <bool SILU>
int launch_grouped(const void* W, const void* X, void* Y, int E, int N, int K,
                   int M, int rows, hipStream_t st) {
  if (E < 1 || N < 1 || K < 1 || (K & 7) || (M < 1 || M > 8)) return -4;
  const int nrb = (rows == 4) ? (N + 3) / 4 : N;
  dim3 grid((unsigned)(E * nrb));
  const uint16_t* w = (const uint16_t*)W;
  const uint16_t* x = (const uint16_t*)X;
  uint16_t* y = (uint16_t*)Y;
  if (rows == 4) {
    switch (M) {
      case 1: moe_grouped_bf16_k<1, 4, SILU><<<grid, 256, 0, st>>>(w, x, y, N, K); break;
      case 2: moe_grouped_bf16_k<2, 4, SILU><<<grid, 256, 0, st>>>(w, x, y, N, K); break;
      case 4: moe_grouped_bf16_k<4, 4, SILU><<<grid, 256, 0, st>>>(w, x, y, N, K); break;
      default: moe_grouped_bf16_k<8, 4, SILU><<<grid, 256, 0, st>>>(w, x, y, N, K); break;
    }
  } else {
    switch (M) {
      case 1: moe_grouped_bf16_k<1, 1, SILU><<<grid, 256, 0, st>>>(w, x, y, N, K); break;
      case 2: moe_grouped_bf16_k<2, 1, SILU><<<grid, 256, 0, st>>>(w, x, y, N, K); break;
      case 4: moe_grouped_bf16_k<4, 1, SILU><<<grid, 256, 0, st>>>(w, x, y, N, K); break;
      default: moe_grouped_bf16_k<8, 1, SILU><<<grid, 256, 0, st>>>(w, x, y, N, K); break;
    }
  }
  return (int)hipGetLastError();
}

// down 投影 + SwiGLU 乘积融合（闭合 SwiGLU：与 up_gate_silu 配对后每层 MoE 仅 2 次发射）
//   Y[e,m,n] = Σ_k (G[e,m,k]·U[e,m,k])·W[e,n,k]
// G=SiLU(gate)、U=up 均为 up_gate_silu 的输出（bf16 [E,M,K]）；W [E,N,K] bf16。
// 乘积在 fp32 寄存器内消费（生产语义是 bf16(G⊙U) 中间张量；本内核少一次舍入，
// 差分脚本以"不降精度"判据覆盖）。
template <int M, int ROWS>
__global__ void moe_down_premult_k(const uint16_t* __restrict__ G,
                                   const uint16_t* __restrict__ U,
                                   const uint16_t* __restrict__ W,
                                   uint16_t* __restrict__ Y, int N, int K) {
  constexpr int TPR = 256 / ROWS;
  constexpr int WPR = TPR / 32;
  const int nrb = (N + ROWS - 1) / ROWS;
  const int e = blockIdx.x / nrb;
  const int rb = blockIdx.x - e * nrb;
  const int sub = threadIdx.x & (TPR - 1);
  const int rr = threadIdx.x / TPR;
  const int row = rb * ROWS + rr;
  const int nvec = K >> 3;

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  __shared__ float red[ROWS][WPR][M];
  if (row < N) {
    const uint4* __restrict__ wr =
        reinterpret_cast<const uint4*>(W) + ((size_t)e * N + row) * nvec;
    const uint4* __restrict__ gr =
        reinterpret_cast<const uint4*>(G) + (size_t)e * M * nvec;
    const uint4* __restrict__ ur =
        reinterpret_cast<const uint4*>(U) + (size_t)e * M * nvec;
    for (int i = sub; i < nvec; i += TPR) {
      const uint4 w = wr[i];
      const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w);  // 8×bf16
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 gv = gr[(size_t)m * nvec + i];
        const uint4 uv = ur[(size_t)m * nvec + i];
        const uint16_t* gp = reinterpret_cast<const uint16_t*>(&gv);
        const uint16_t* up = reinterpret_cast<const uint16_t*>(&uv);
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float gu = q4bf::to_f(gp[j]) * q4bf::to_f(up[j]);  // fp32 乘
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
      float s = red[rr][0][m];
#pragma unroll
      for (int w = 1; w < WPR; ++w) s += red[rr][w][m];
      Y[((size_t)e * M + m) * N + row] = q4bf::from_f(s);
    }
  }
}

int launch_down_premult(const void* G, const void* U, const void* W, void* Y,
                        int E, int N, int K, int M, int rows, hipStream_t st) {
  if (E < 1 || N < 1 || K < 1 || (K & 7) || (M < 1 || M > 8)) return -4;
  const int nrb = (rows == 4) ? (N + 3) / 4 : N;
  dim3 grid((unsigned)(E * nrb));
  const uint16_t* g = (const uint16_t*)G;
  const uint16_t* u = (const uint16_t*)U;
  const uint16_t* w = (const uint16_t*)W;
  uint16_t* y = (uint16_t*)Y;
  if (rows == 4) {
    switch (M) {
      case 1: moe_down_premult_k<1, 4><<<grid, 256, 0, st>>>(g, u, w, y, N, K); break;
      case 2: moe_down_premult_k<2, 4><<<grid, 256, 0, st>>>(g, u, w, y, N, K); break;
      case 4: moe_down_premult_k<4, 4><<<grid, 256, 0, st>>>(g, u, w, y, N, K); break;
      default: moe_down_premult_k<8, 4><<<grid, 256, 0, st>>>(g, u, w, y, N, K); break;
    }
  } else {
    switch (M) {
      case 1: moe_down_premult_k<1, 1><<<grid, 256, 0, st>>>(g, u, w, y, N, K); break;
      case 2: moe_down_premult_k<2, 1><<<grid, 256, 0, st>>>(g, u, w, y, N, K); break;
      case 4: moe_down_premult_k<4, 1><<<grid, 256, 0, st>>>(g, u, w, y, N, K); break;
      default: moe_down_premult_k<8, 1><<<grid, 256, 0, st>>>(g, u, w, y, N, K); break;
    }
  }
  return (int)hipGetLastError();
}

}  // namespace q4moe

extern "C" {

// rows: 1（M=1 最优）或 4（M≥2 更优，与旧 FP16 版 dispatch 一致）。
// silu: 0 纯 GEMM（down 用）；1 = gate/up 用（SiLU 就地，输出即激活后 bf16）。
int q4_moe_grouped_bf16(const void* W, const void* X, void* Y, int E, int N, int K,
                        int M, int rows, int silu, hipStream_t st) {
  return silu ? q4moe::launch_grouped<true>(W, X, Y, E, N, K, M, rows, st)
              : q4moe::launch_grouped<false>(W, X, Y, E, N, K, M, rows, st);
}

// SwiGLU 闭合：G=SiLU(gate) 与 U=up 的乘积直接在 down GEMM 内消费。
int q4_moe_down_premult(const void* G, const void* U, const void* W, void* Y,
                        int E, int N, int K, int M, int rows, hipStream_t st) {
  return q4moe::launch_down_premult(G, U, W, Y, E, N, K, M, rows, st);
}

int q4_moe_pick_bf16(int M) { return (M <= 1) ? 1 : 4; }

}  // extern "C"
