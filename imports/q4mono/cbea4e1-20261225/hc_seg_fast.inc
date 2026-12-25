// hc_seg.inc — reusable HC segment body (combine_norm -> down+silu/inject -> up+gate_mix)
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <math.h>
#include "mono_runtime.cuh"

namespace q4hcse {
constexpr int NCTA = 240, NTHR = 512;
constexpr int MAXM = 4, HIDDEN = 2048, HC = 4, HC_DIM = HIDDEN * HC;
constexpr int LORA = 256, N_DOWN = 272;

__device__ __forceinline__ float to_f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint16_t from_f(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7F800000u) == 0x7F800000u) {
    uint32_t hi = ((u >> 16) & 0x7FFFu) | ((u >> 31) << 15);
    if ((u & 0x7FFFFFu) != 0u && (hi & 0x7Fu) == 0u) hi |= 1u;
    return (uint16_t)hi;
  }
  return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
  for (int o = 32; o; o >>= 1) v += __shfl_xor(v, o, 64);
  return v;
}

struct Params {
  const uint16_t* residual;
  const uint16_t* prev_block;
  const uint16_t* prev_inj;
  const uint16_t* norm_w;
  const uint16_t* w_down;
  const uint16_t* w_up;
  uint16_t* residual_out;
  uint16_t* xn;
  uint16_t* lora;
  uint16_t* injection;
  uint16_t* block_input;
  int* sync_cnt;
  int* sync_rel;
  int M;
  int has_prev;
  float eps;
};

__device__ __forceinline__ void hc_seg_body(const Params& p, int cta, int tid) {
  const int w64 = tid >> 6, lane64 = tid & 63;
  const int M = p.M;
  // S0 combine_norm
  const int nc = M * HC;
  if (cta < nc) {
    const int m = cta / HC, s = cta - m * HC;
    const float inj_scale = p.has_prev ? (2.f * sigmoid(to_f(p.prev_inj[m * HC + s]) * 0.25f)) : 0.f;
    float local_sq = 0.f;
    for (int i = tid; i < HIDDEN; i += NTHR) {
      const int off = s * HIDDEN + i;
      float rv = to_f(p.residual[(size_t)m * HC_DIM + off]);
      if (p.has_prev) rv += to_f(p.prev_block[(size_t)m * HIDDEN + i]) * inj_scale;
      const uint16_t rb = from_f(rv);
      p.residual_out[(size_t)m * HC_DIM + off] = rb;
      const float x = to_f(rb);
      local_sq += x * x;
    }
    __shared__ float red[8];
    float v = local_sq;
#pragma unroll
    for (int o = 32; o; o >>= 1) v += __shfl_xor(v, o, 64);
    if (lane64 == 0) red[w64] = v;
    __syncthreads();
    __shared__ float rrms;
    if (tid == 0) {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += red[i];
      rrms = rsqrtf(ss / (float)HIDDEN + p.eps);
    }
    __syncthreads();
    for (int i = tid; i < HIDDEN; i += NTHR) {
      const int off = s * HIDDEN + i;
      const float x = to_f(p.residual_out[(size_t)m * HC_DIM + off]);
      float y = x * rrms;
      y += y * to_f(p.norm_w[off]);
      p.xn[(size_t)m * HC_DIM + off] = from_f(y);
    }
  }
  q4rt::grid_barrier_auto(p.sync_cnt, p.sync_rel, cta, NCTA);
  // S1 down+silu/inject: one CTA per (n, m), 8 waves split K=8192 (1024 each).
  __shared__ float part[8];
  __shared__ uint16_t dout;
  const int ntasks = (LORA + HC) * M;
  for (int task = cta; task < ntasks; task += NCTA) {
    const int n = task / M, m = task - n * M;
    const uint4* xv = reinterpret_cast<const uint4*>(p.xn + (size_t)m * HC_DIM);
    const uint4* wv = reinterpret_cast<const uint4*>(p.w_down + (size_t)n * HC_DIM);
    const int nvec = HC_DIM >> 3;  // 1024 uint4
    // wave w64 covers [w64*128, (w64+1)*128) uint4
    const int base = w64 * 128;
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int i = base + c * 64 + lane64;
      if (i < nvec) {
        uint4 w4 = wv[i], x4 = xv[i];
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w4);
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(&x4);
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
          a0 = fmaf(to_f(wp[j]), to_f(xp[j]), a0);
          a1 = fmaf(to_f(wp[j + 1]), to_f(xp[j + 1]), a1);
        }
      }
    }
    float a = wave_sum(a0 + a1);
    if (lane64 == 0) part[w64] = a;
    __syncthreads();
    if (tid == 0) {
      float sum = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) sum += part[i];
      const uint16_t d = from_f(sum);
      if (n < LORA) {
        const float x = to_f(d) * 0.25f;
        p.lora[(size_t)m * LORA + n] = from_f(x * sigmoid(x));
      } else {
        p.injection[(size_t)m * HC + (n - LORA)] = d;
      }
    }
    __syncthreads();
  }
  q4rt::grid_barrier_auto(p.sync_cnt, p.sync_rel, cta, NCTA);
  // S2 up+gate_mix: one wave per output j, weight loaded once for all M tokens.
  const int gw = cta * 8 + w64, nw = NCTA * 8;
  for (int jj = gw; jj < HIDDEN; jj += nw) {
    float sum[MAXM];
#pragma unroll
    for (int m = 0; m < MAXM; ++m) sum[m] = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
      const uint16_t* wr = p.w_up + (size_t)(s * HIDDEN + jj) * LORA;
      const uint2 w4 = reinterpret_cast<const uint2*>(wr)[lane64];
      const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w4);
      float acc[MAXM];
#pragma unroll
      for (int m = 0; m < MAXM; ++m) acc[m] = 0.f;
#pragma unroll
      for (int m = 0; m < MAXM; ++m) {
        if (m < M) {
          const uint16_t* lr = p.lora + (size_t)m * LORA;
          const uint2 l4 = reinterpret_cast<const uint2*>(lr)[lane64];
          const uint16_t* lp = reinterpret_cast<const uint16_t*>(&l4);
#pragma unroll
          for (int q = 0; q < 4; ++q) acc[m] = fmaf(to_f(lp[q]), to_f(wp[q]), acc[m]);
        }
      }
#pragma unroll
      for (int m = 0; m < MAXM; ++m) {
        if (m < M) {
          const float a = wave_sum(acc[m]);
          const uint16_t gb = from_f(a);
          sum[m] += sigmoid(to_f(gb)) * to_f(p.xn[(size_t)m * HC_DIM + s * HIDDEN + jj]);
        }
      }
    }
    if (lane64 == 0) {
#pragma unroll
      for (int m = 0; m < MAXM; ++m) {
        if (m < M) p.block_input[(size_t)m * HIDDEN + jj] = from_f(sum[m] * 0.25f);
      }
    }
  }
}
}  // namespace q4hcse
