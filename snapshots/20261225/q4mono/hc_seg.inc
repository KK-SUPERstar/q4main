// hc_seg.inc — HC segment body (combine_norm -> down+silu/inject -> up+gate_mix)
// Templated on M so inner loops fully unroll and weights are read once for all M tokens.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <math.h>
#include "mono_runtime.cuh"
#pragma clang fp contract(off)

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
__device__ __forceinline__ float sigmoid_acc(float x) { return 1.f / (1.f + expf(-x)); }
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
  int lora_ld;
};

template<int MT>
__device__ __forceinline__ void hc_seg_body_t(const Params& p, int cta, int tid) {
  const int w64 = tid >> 6, lane64 = tid & 63;
  // S0 combine_norm — exact production Triton layout: [4 tiles x 512]
  // sizePerThread=[1,8], threadsPerWarp=[1,64], warpsPerCTA=[4,1].
  // Warp = tile, lane owns 8 contiguous elements; local sum is sequential
  // left fold of 8 squares; warp tree = xor 8/4/2/1 within 16-lane rows then
  // ((r3+r2)+(r1+r0)); warp tile partials combined as (p0+p2)+(p1+p3).
  const int nc = MT * HC;
  if (cta < nc) {
    const int m = cta / HC, s = cta - m * HC;
    __shared__ float red[4];
    __shared__ float rrms;
    float xs[8];
    if (tid < 256) {
      const int tile = tid >> 6;
      const int lane = tid & 63;
      const int base = tile * 512 + lane * 8;
      const float inj_scale = p.has_prev ? (2.f * sigmoid(to_f(p.prev_inj[m * HC + s]) * 0.25f)) : 0.f;
      float local_sq = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int i = base + k;
        const int off = s * HIDDEN + i;
        float rv = to_f(p.residual[(size_t)m * HC_DIM + off]);
        if (p.has_prev) rv += to_f(p.prev_block[(size_t)m * HIDDEN + i]) * inj_scale;
        const uint16_t rb = from_f(rv);
        p.residual_out[(size_t)m * HC_DIM + off] = rb;
        const float x = to_f(rb);
        xs[k] = x;
        local_sq += x * x;
      }
      float v = local_sq;
#pragma unroll
      for (int o = 8; o; o >>= 1) v += __shfl_xor(v, o, 64);
      // Exact DPP reduction tail: row_bcast15 + row_bcast31 order.
      const float r0 = __shfl(v, 15, 64), r1 = __shfl(v, 31, 64);
      const float r2 = __shfl(v, 47, 64), r3 = __shfl(v, 63, 64);
      if (lane == 0) red[tile] = (r3 + r2) + (r1 + r0);
    }
    __syncthreads();
    if (tid == 0) {
      // Production cross-warp tile combine order: (p0+p2)+(p1+p3)
      rrms = rsqrtf(((red[0] + red[2]) + (red[1] + red[3])) / (float)HIDDEN + p.eps);
    }
    __syncthreads();
    if (tid < 256) {
      const int tile = tid >> 6;
      const int lane = tid & 63;
      const int base = tile * 512 + lane * 8;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int i = base + k;
        const int off = s * HIDDEN + i;
        float y = xs[k] * rrms;
        y += y * to_f(p.norm_w[off]);
        p.xn[(size_t)m * HC_DIM + off] = from_f(y);
      }
    }
  }
  q4rt::grid_barrier_auto(p.sync_cnt, p.sync_rel, cta, NCTA);
  // S1 down+silu/inject: bit-exact production split-K CG GEMV.
  // Production plan for N>=272,K=8192: split=8, kper=1024; each warp owns one
  // (row n, split z) partial with lane-strided 8xbf16 uint4 loads, alternating
  // acc0/acc1 FMA + shfl_down tree; reducer sums z=0..7 in fixed order from 0.f.
  // Here one 256-thread half-CTA reproduces all 8 z warps for one row; the two
  // halves handle n=cta and n=cta+NCTA (second valid for cta<20).
  const int ntasks = LORA + HC;
  constexpr int RS = 8;
  constexpr int KPER = HC_DIM / RS;   // 1024
  __shared__ float pz[2][MAXM][RS];
  const int slot = tid >> 8;          // 0 or 1
  const int lwarp = (tid >> 5) & 7;   // z split
  const int lane = tid & 31;
  const int row_n = cta + slot * NCTA;
  if (row_n < ntasks) {
    const int k0 = lwarp * KPER;
    const uint16_t* __restrict__ w = p.w_down + (size_t)row_n * HC_DIM;
    const int vecN = KPER >> 3;       // 128
    float a0[MT], a1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) { a0[m] = 0.f; a1[m] = 0.f; }
    for (int i = lane; i < vecN; i += 32) {
      const int kk = k0 + (i << 3);
      uint4 w4 = *reinterpret_cast<const uint4*>(w + kk);
      const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w4);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        uint4 x4 = *reinterpret_cast<const uint4*>(p.xn + (size_t)m * HC_DIM + kk);
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(&x4);
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
          a0[m] = fmaf(to_f(xp[j]), to_f(wp[j]), a0[m]);
          a1[m] = fmaf(to_f(xp[j + 1]), to_f(wp[j + 1]), a1[m]);
        }
      }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      float v = a0[m] + a1[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
      if (lane == 0) pz[slot][m][lwarp] = v;
    }
  }
  __syncthreads();
  if ((tid & 255) == 0 && row_n < ntasks) {
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      float acc = 0.f;
#pragma unroll
      for (int z = 0; z < RS; ++z) acc += pz[slot][m][z];
      const uint16_t d = from_f(acc);
      if (row_n < LORA) {
        // Production: raw bf16 output, then hc_silu(x/hc) as bf16->fp32->bf16.
        const float x = to_f(d) * 0.25f;
        p.lora[(size_t)m * LORA + row_n] = from_f(x * sigmoid_acc(x));
      } else {
        p.injection[(size_t)m * HC + (row_n - LORA)] = d;
      }
    }
  }
  __syncthreads();
  q4rt::grid_barrier_auto(p.sync_cnt, p.sync_rel, cta, NCTA);
  // S2 up+gate_mix: bit-exact production base path semantics.
  // Base (Q4_HC_HIP_CANDIDATE unset) runs up via split-K CG GEMV
  // (K=256,N=8192 -> split=1,kper=256): each lane owns 8 contiguous K
  // elements, alternating a0/a1 FMA chain, v=a0+a1 then shfl_down tree
  // over 32 lanes; reducer rounds each gate logit to BF16. Then Triton
  // hc_gate_mix sums s=0..3 sequentially: acc += sigmoid(bf16(gate_s))*xn_s,
  // and rounds acc*0.25 to BF16.
  const int s2_lane = tid & 31;
  const int s2_warp = tid >> 5;
  const int s2_j = s2_warp * NCTA + cta;
  if (s2_j < HIDDEN) {
    const int kbase = s2_lane << 3;
    float lf[MT][8];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      uint4 l4 = *reinterpret_cast<const uint4*>(p.lora + (size_t)m * LORA + kbase);
      const uint16_t* lp = reinterpret_cast<const uint16_t*>(&l4);
#pragma unroll
      for (int i = 0; i < 8; ++i) lf[m][i] = to_f(lp[i]);
    }
    float sum[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) sum[m] = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
      uint4 w4 = *reinterpret_cast<const uint4*>(
          p.w_up + (size_t)(s * HIDDEN + s2_j) * LORA + kbase);
      const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w4);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
          a0 = fmaf(lf[m][i], to_f(wp[i]), a0);
          a1 = fmaf(lf[m][i + 1], to_f(wp[i + 1]), a1);
        }
        float v = a0 + a1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
        if (s2_lane == 0) {
          float acc0 = 0.f;
          acc0 = __fadd_rn(acc0, v);
          const float gbf = to_f(from_f(acc0));
          // dcc ignores the file-scope fp contract(off) pragma and fuses this
          // mul+add into FMA.  Keep default fast FMA for all hot loops, but
          // force this one product to materialize before the IEEE add so it
          // matches production Triton hc_gate_mix at BF16 rounding midpoints.
          float term = __fmul_rn(sigmoid(gbf),
              to_f(p.xn[(size_t)m * HC_DIM + s * HIDDEN + s2_j]));
          asm volatile("" : "+v"(term));
          sum[m] = __fadd_rn(sum[m], term);
        }
      }
    }
    if (s2_lane == 0) {
#pragma unroll
      for (int m = 0; m < MT; ++m)
        p.block_input[(size_t)m * HIDDEN + s2_j] = from_f(__fmul_rn(sum[m], 0.25f));
    }
  }
}

__device__ __forceinline__ void hc_seg_body(const Params& p, int cta, int tid) {
  switch (p.M) {
    case 1: hc_seg_body_t<1>(p, cta, tid); break;
    case 2: hc_seg_body_t<2>(p, cta, tid); break;
    case 3: hc_seg_body_t<3>(p, cta, tid); break;
    default: hc_seg_body_t<4>(p, cta, tid); break;
  }
}

// Standalone S0 / S2 bodies used by Hybrid HC when the down projection stays
// on the production hipBLAS path (strict Gate-1 bitwise parity).
template<int MT>
__device__ __forceinline__ void hc_s0_body_t(const Params& p) {
  const int cta = blockIdx.x, tid = threadIdx.x;
  const int nc = MT * HC;
  if (cta >= nc) return;
  const int m = cta / HC, s = cta - m * HC;
  __shared__ float red[4];
  __shared__ float rrms;
  float xs[8];
  float wn[8];
  if (tid < 256) {
    const int tile = tid >> 6;
    const int lane = tid & 63;
    const int base = tile * 512 + lane * 8;
    const int off = s * HIDDEN + base;
    const float inj_scale = p.has_prev ? (2.f * sigmoid(to_f(p.prev_inj[m * HC + s]) * 0.25f)) : 0.f;
    const uint4 rv4 = *reinterpret_cast<const uint4*>(p.residual + (size_t)m * HC_DIM + off);
    uint4 pv4 = {0u, 0u, 0u, 0u};
    if (p.has_prev) pv4 = *reinterpret_cast<const uint4*>(p.prev_block + (size_t)m * HIDDEN + base);
    const uint16_t* rp = reinterpret_cast<const uint16_t*>(&rv4);
    const uint16_t* pp = reinterpret_cast<const uint16_t*>(&pv4);
    const uint4 nw4 = *reinterpret_cast<const uint4*>(p.norm_w + off);
    const uint16_t* nwp = reinterpret_cast<const uint16_t*>(&nw4);
#pragma unroll
    for (int k = 0; k < 8; ++k) wn[k] = to_f(nwp[k]);
    uint16_t outv[8];
    float local_sq = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float rv = to_f(rp[k]);
      if (p.has_prev) rv += to_f(pp[k]) * inj_scale;
      const uint16_t rb = from_f(rv);
      outv[k] = rb;
      const float x = to_f(rb);
      xs[k] = x;
      local_sq += x * x;
    }
    *reinterpret_cast<uint4*>(p.residual_out + (size_t)m * HC_DIM + off) =
        *reinterpret_cast<const uint4*>(outv);
    float v = local_sq;
#pragma unroll
    for (int o = 8; o; o >>= 1) v += __shfl_xor(v, o, 64);
    const float r0 = __shfl(v, 15, 64), r1 = __shfl(v, 31, 64);
    const float r2 = __shfl(v, 47, 64), r3 = __shfl(v, 63, 64);
    if (lane == 0) red[tile] = (r3 + r2) + (r1 + r0);
  }
  __syncthreads();
  if (tid == 0) {
    rrms = rsqrtf(((red[0] + red[2]) + (red[1] + red[3])) / (float)HIDDEN + p.eps);
  }
  __syncthreads();
  if (tid < 256) {
    const int tile = tid >> 6;
    const int lane = tid & 63;
    const int base = tile * 512 + lane * 8;
    const int off = s * HIDDEN + base;
    uint16_t yv[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float y = xs[k] * rrms;
      y += y * wn[k];
      yv[k] = from_f(y);
    }
    *reinterpret_cast<uint4*>(p.xn + (size_t)m * HC_DIM + off) =
        *reinterpret_cast<const uint4*>(yv);
  }
}

template<int MT>
__device__ __forceinline__ void hc_s2_body_t(const Params& p) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int j = blockIdx.x * 16 + warp;
  __shared__ float sl[MT * 256];
  if (tid < 256) {
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const uint16_t* lrow = p.lora + (size_t)m * (p.lora_ld ? p.lora_ld : LORA);
      const float v0 = to_f(lrow[tid]);
      const float x = v0 * 0.25f;
      const float sv = x / (1.f + __expf(-x));
      sl[m * 256 + tid] = to_f(from_f(sv));
    }
  }
  __syncthreads();
  if (j >= HIDDEN) return;
  float lf[MT][8];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int i = 0; i < 8; ++i) lf[m][i] = sl[m * 256 + lane * 8 + i];
  float sum[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) sum[m] = 0.f;
  uint4 wv[HC];
#pragma unroll
  for (int s = 0; s < HC; ++s) {
    const uint16_t* wr = p.w_up + (size_t)(s * HIDDEN + j) * LORA;
    wv[s] = reinterpret_cast<const uint4*>(wr)[lane];
  }
#pragma unroll
  for (int s = 0; s < HC; ++s) {
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv[s]);
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      float a0 = 0.f, a1 = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        a0 = fmaf(lf[m][i], to_f(wp[i]), a0);
        a1 = fmaf(lf[m][i + 1], to_f(wp[i + 1]), a1);
      }
      acc[m] = a0 + a1;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1)
#pragma unroll
      for (int m = 0; m < MT; ++m) acc[m] += __shfl_down(acc[m], o, 32);
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = __shfl(acc[m], 0, 32);
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const float gbf = to_f(from_f(acc[m]));
      sum[m] += sigmoid(gbf) * to_f(p.xn[(size_t)m * HC_DIM + s * HIDDEN + j]);
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < MT; ++m) p.block_input[(size_t)m * HIDDEN + j] = from_f(sum[m] * 0.25f);
  }
}

__device__ __forceinline__ void hc_s2_row_body(const Params& p) {
  const int tid = threadIdx.x;
  const int m = blockIdx.y;
  __shared__ float sl[256];
  if (tid < 256) {
    const uint16_t* lrow = p.lora + (size_t)m * (p.lora_ld ? p.lora_ld : LORA);
    sl[tid] = to_f(lrow[tid]);
  }
  __syncthreads();
  if (tid >= 16) return;
  const int j = blockIdx.x * 16 + tid;
  if (j >= HIDDEN) return;
  const uint16_t* xrow = p.xn + (size_t)m * HC_DIM;
  float out = 0.f;
#pragma unroll
  for (int s = 0; s < HC; ++s) {
    float acc = 0.f;
    for (int k = 0; k < LORA; ++k) {
      const uint16_t wv = p.w_up[(size_t)(s * HIDDEN + j) * LORA + k];
      acc = fmaf(sl[k], to_f(wv), acc);
    }
    const uint16_t gb = from_f(acc);
    const float gate = to_f(gb);
    out += (1.f / (1.f + __expf(-gate))) * to_f(xrow[s * HIDDEN + j]);
  }
  p.block_input[(size_t)m * HIDDEN + j] = from_f(out * 0.25f);
}

__device__ __forceinline__ void hc_s0_body(const Params& p) {
  switch (p.M) {
    case 1: hc_s0_body_t<1>(p); break;
    case 2: hc_s0_body_t<2>(p); break;
    case 3: hc_s0_body_t<3>(p); break;
    default: hc_s0_body_t<4>(p); break;
  }
}
__device__ __forceinline__ void hc_s2_body(const Params& p) {
  switch (p.M) {
    case 1: hc_s2_body_t<1>(p); break;
    case 2: hc_s2_body_t<2>(p); break;
    case 3: hc_s2_body_t<3>(p); break;
    default: hc_s2_body_t<4>(p); break;
  }
}
}  // namespace q4hcse
