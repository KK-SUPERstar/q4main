// hc_layer.hip — persistent HC segment (combine_norm -> down+silu/inject -> up+gate_mix)
// gfx936: 240 CTA x 512 threads, wave64.  Matches Qwen4 hyperconnection semantics.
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
  const uint16_t* residual;     // [M, 8192]
  const uint16_t* prev_block;   // [M, 2048] or null
  const uint16_t* prev_inj;     // [M, 4] or null
  const uint16_t* norm_w;       // [8192]
  const uint16_t* w_down;       // [272, 8192] row-major
  const uint16_t* w_up;         // [8192, 256] row-major
  uint16_t* residual_out;       // [M, 8192]
  uint16_t* xn;                 // [M, 8192]
  uint16_t* lora;               // [M, 256] post-silu bf16
  uint16_t* injection;          // [M, 4]
  uint16_t* block_input;        // [M, 2048]
  int* sync_cnt;
  int* sync_rel;
  int M;
  int has_prev;
  float eps;
};

__global__ __launch_bounds__(NTHR, 1) void hc_layer_kernel(Params p) {
  const int cta = blockIdx.x, tid = threadIdx.x;
  const int w64 = tid >> 6, lane64 = tid & 63;   // gfx936 wave64
  const int M = p.M;

  // S0: combine_norm, one CTA per (row, branch), 2048 elements per branch.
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

  // S1: down projection + silu for lora[0:256], pass-through injection[256:260].
  const int gw = cta * 8 + w64;     // 8 wave64 per CTA
  const int nw = NCTA * 8;
  const int ntasks = M * (LORA + HC);
  for (int task = gw; task < ntasks; task += nw) {
    const int m = task / (LORA + HC);
    const int n = task - m * (LORA + HC);
    const uint4* xv = reinterpret_cast<const uint4*>(p.xn + (size_t)m * HC_DIM);
    const uint4* wv = reinterpret_cast<const uint4*>(p.w_down + (size_t)n * HC_DIM);
    float a0 = 0.f, a1 = 0.f;
    for (int i = lane64; i < (HC_DIM >> 3); i += 64) {
      uint4 w4 = wv[i], x4 = xv[i];
      const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w4);
      const uint16_t* xp = reinterpret_cast<const uint16_t*>(&x4);
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        a0 = fmaf(to_f(wp[j]), to_f(xp[j]), a0);
        a1 = fmaf(to_f(wp[j + 1]), to_f(xp[j + 1]), a1);
      }
    }
    float a = wave_sum(a0 + a1);
    if (lane64 == 0) {
      const uint16_t d = from_f(a);   // Linear bf16 boundary
      if (n < LORA) {
        const float x = to_f(d) * 0.25f;
        p.lora[(size_t)m * LORA + n] = from_f(x * sigmoid(x));
      } else {
        p.injection[(size_t)m * HC + (n - LORA)] = d;
      }
    }
  }
  q4rt::grid_barrier_auto(p.sync_cnt, p.sync_rel, cta, NCTA);

  // S2: up projection + sigmoid gate mix over 4 branches.
  const int utasks = M * HIDDEN;
  for (int task = gw; task < utasks; task += nw) {
    const int m = task / HIDDEN, jj = task - m * HIDDEN;
    const uint16_t* lr = p.lora + (size_t)m * LORA;
    float sum = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
      const uint16_t* wr = p.w_up + (size_t)(s * HIDDEN + jj) * LORA;
      float a0 = 0.f, a1 = 0.f;
      for (int k = lane64; k < LORA; k += 64) {
        a0 = fmaf(to_f(lr[k]), to_f(wr[k]), a0);
      }
      float a = wave_sum(a0 + a1);
      const uint16_t gb = from_f(a);  // production bf16 gate boundary
      sum += sigmoid(to_f(gb)) * to_f(p.xn[(size_t)m * HC_DIM + s * HIDDEN + jj]);
    }
    if (lane64 == 0) p.block_input[(size_t)m * HIDDEN + jj] = from_f(sum * 0.25f);
  }
}
}  // namespace q4hcse

extern "C" int q4_hc_seg_launch(const void* ps, void* st) {
  q4hcse::Params p = *reinterpret_cast<const q4hcse::Params*>(ps);
  if (p.M < 1 || p.M > q4hcse::MAXM) return -4;
  q4hcse::hc_layer_kernel<<<q4hcse::NCTA, q4hcse::NTHR, 0, (hipStream_t)st>>>(p);
  return (int)hipGetLastError();
}
