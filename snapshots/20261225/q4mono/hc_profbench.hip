// hc_seg.inc — HC segment body (combine_norm -> down+silu/inject -> up+gate_mix)
// Templated on M so inner loops fully unroll and weights are read once for all M tokens.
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

template<int MT, int MODE>
__device__ __forceinline__ void hc_seg_body_t(const Params& p, int cta, int tid) {
  const int w64 = tid >> 6, lane64 = tid & 63;
  // S0 combine_norm
  const int nc = MT * HC;
  if (!(MODE & 1) && cta < nc) {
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
  // S1 down+silu/inject: one CTA per weight row; all 512 threads split K; weights read once for MT tokens
  __shared__ float red1[8 * MT];
  const int ntasks = LORA + HC;
  if (!(MODE & 2)) for (int n = cta; n < ntasks; n += NCTA) {
    const uint4* wv = reinterpret_cast<const uint4*>(p.w_down + (size_t)n * HC_DIM);
    float a0[MT], a1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) { a0[m] = 0.f; a1[m] = 0.f; }
    for (int i = tid; i < (HC_DIM >> 3); i += NTHR) {
      uint4 w4 = wv[i];
      const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w4);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        uint4 x4 = reinterpret_cast<const uint4*>(p.xn + (size_t)m * HC_DIM)[i];
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(&x4);
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
          a0[m] = fmaf(to_f(wp[j]), to_f(xp[j]), a0[m]);
          a1[m] = fmaf(to_f(wp[j + 1]), to_f(xp[j + 1]), a1[m]);
        }
      }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      float v = wave_sum(a0[m] + a1[m]);
      if (lane64 == 0) red1[w64 * MT + m] = v;
    }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        float a = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) a += red1[w * MT + m];
        const uint16_t d = from_f(a);
        if (n < LORA) {
          const float x = to_f(d) * 0.25f;
          p.lora[(size_t)m * LORA + n] = from_f(x * sigmoid(x));
        } else {
          p.injection[(size_t)m * HC + (n - LORA)] = d;
        }
      }
    }
    __syncthreads();
  }
  q4rt::grid_barrier_auto(p.sync_cnt, p.sync_rel, cta, NCTA);
  // S2 up+gate_mix: one wave64 per output jj; weight loaded once (uint2 = 4 bf16/lane) for all MT tokens
  const int gw = cta * 8 + w64;
  const int nw = NCTA * 8;
  if (!(MODE & 4)) for (int jj = gw; jj < HIDDEN; jj += nw) {
    // preload lora for all MT tokens into registers (4 bf16 per lane -> 4 floats per token)
    float l0[MT], l1[MT], l2[MT], l3[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const uint2 l4 = reinterpret_cast<const uint2*>(p.lora + (size_t)m * LORA)[lane64];
      l0[m] = to_f((uint16_t)(l4.x & 0xffffu));
      l1[m] = to_f((uint16_t)(l4.x >> 16));
      l2[m] = to_f((uint16_t)(l4.y & 0xffffu));
      l3[m] = to_f((uint16_t)(l4.y >> 16));
    }
    float sum[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) sum[m] = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
      const uint16_t* wr = p.w_up + (size_t)(s * HIDDEN + jj) * LORA;
      const uint2 w4 = reinterpret_cast<const uint2*>(wr)[lane64];
      const float w0 = to_f((uint16_t)(w4.x & 0xffffu));
      const float w1 = to_f((uint16_t)(w4.x >> 16));
      const float w2 = to_f((uint16_t)(w4.y & 0xffffu));
      const float w3 = to_f((uint16_t)(w4.y >> 16));
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        float acc = l0[m] * w0;
        acc = fmaf(l1[m], w1, acc);
        acc = fmaf(l2[m], w2, acc);
        acc = fmaf(l3[m], w3, acc);
        const float a = wave_sum(acc);
        const uint16_t gb = from_f(a);
        sum[m] += sigmoid(to_f(gb)) * to_f(p.xn[(size_t)m * HC_DIM + s * HIDDEN + jj]);
      }
    }
    if (lane64 == 0) {
#pragma unroll
      for (int m = 0; m < MT; ++m) p.block_input[(size_t)m * HIDDEN + jj] = from_f(sum[m] * 0.25f);
    }
  }
}


} // namespace q4hcse
#define MK_BENCH(MODE) \
__global__ __launch_bounds__(q4hcse::NTHR,1) void bench_##MODE(q4hcse::Params p) { \
  q4hcse::hc_seg_body_t<3,(MODE)>(p, blockIdx.x, threadIdx.x); \
} \
extern "C" int run_mode##MODE(const void* ps, void* st) { \
  bench_##MODE<<<q4hcse::NCTA, q4hcse::NTHR, 0, (hipStream_t)st>>>(*reinterpret_cast<const q4hcse::Params*>(ps)); \
  return (int)hipGetLastError(); \
}
MK_BENCH(0)
MK_BENCH(1)
MK_BENCH(2)
MK_BENCH(4)
MK_BENCH(7)
