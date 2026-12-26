// qsa_prepare.hip — persistent QSA prepare: local qkv_proj GEMV -> QK GemmaRMSNorm
// -> NeoX RoPE -> K/V cache write at slot_mapping (TP2 local: NH=8, KV=1, HD=256).
#include <hip/hip_runtime.h>
#include <cstdint>
#include <math.h>
#include "mono_runtime.cuh"

namespace q4qsap {
constexpr int NCTA = 240, NTHR = 512, MAXM = 4;
constexpr int HIDDEN = 2048, NH = 8, KVH = 1, HD = 256, ROTDIM = 64;
constexpr int QGATE = NH * HD * 2;       // 4096
constexpr int QKV_N = QGATE + KVH * HD * 2;  // 4608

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
__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
  for (int o = 32; o; o >>= 1) v += __shfl_xor(v, o, 64);
  return v;
}

struct Params {
  const uint16_t* x;          // [M, 2048]
  const uint16_t* w_qkv;      // [4608, 2048] row-major local fused q+gate/k/v
  const uint16_t* q_norm_w;   // [256]
  const uint16_t* k_norm_w;   // [256]
  const int* positions;       // [M]
  const int* slot_mapping;    // [M] flat slot in KV cache
  uint16_t* kv_tmp;           // [M, 4608]
  uint16_t* q_out;            // [M, 8, 256] post-norm/rope
  uint16_t* gate_out;         // [M, 8, 256]
  uint16_t* k_cache;          // [num_pages, page_size, 256]
  uint16_t* v_cache;          // [num_pages, page_size, 256]
  int* sync_cnt;
  int* sync_rel;
  int M;
  int num_pages;
  int page_size;
  float eps;
  float theta;
  int rotary_dim;
  int kv_stride;   // elements per token slot; 0 => HD contiguous, 512 => interleaved K/V cache
};

template<int MT>
__device__ __attribute__((noinline)) void prepare_body_t(const Params& p, int cta, int tid) {
  __shared__ float red[8];
  __shared__ float rrms_s;
  __shared__ uint16_t buf[HD];
  const int w64 = tid >> 6, lane64 = tid & 63;
  constexpr int M = MT;

  // S0: qkv GEMV. One wave64 per output row; weight loaded once for all M rows.
  const int gw = cta * 8 + w64, nw = NCTA * 8;
  for (int n = gw; n < QKV_N; n += nw) {
    const uint4* wv = reinterpret_cast<const uint4*>(p.w_qkv + (size_t)n * HIDDEN);
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;
    const int nvec = HIDDEN >> 3;
#pragma unroll
    for (int k = lane64; k < nvec; k += 64) {
      uint4 w4 = wv[k];
      const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w4);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        uint4 x4 = reinterpret_cast<const uint4*>(p.x + (size_t)m * HIDDEN)[k];
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(&x4);
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
          a0 = fmaf(to_f(wp[j]), to_f(xp[j]), a0);
          a1 = fmaf(to_f(wp[j + 1]), to_f(xp[j + 1]), a1);
        }
        acc[m] += a0 + a1;
      }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      float a = wave_sum(acc[m]);
      if (lane64 == 0) p.kv_tmp[(size_t)m * QKV_N + n] = from_f(a);
    }
  }
  q4rt::grid_barrier_auto(p.sync_cnt, p.sync_rel, cta, NCTA);

  // S1: one CTA per (token, q-head) or (token, kv-head).
  const int ntasks = M * (NH + 1);
  for (int task = cta; task < ntasks; task += NCTA) {
    const int m = task / (NH + 1), part = task - m * (NH + 1);
    const bool is_q = part < NH;
    const int h = is_q ? part : 0;
    const int row_base = is_q ? h * (2 * HD) : QGATE;
    const uint16_t* src = p.kv_tmp + (size_t)m * QKV_N + row_base;
    const uint16_t* nwgt = is_q ? p.q_norm_w : p.k_norm_w;
    float sq = 0.f;
    if (tid < HD) {
      const float xv = to_f(src[tid]);
      sq = xv * xv;
    }
    if (lane64 == 0) red[w64] = 0.f;
    __syncthreads();
    if (tid < HD) {
      // reduce within wave64 (threads 0..255 => waves 0..3)
      float v = sq;
#pragma unroll
      for (int o = 32; o; o >>= 1) v += __shfl_xor(v, o, 64);
      if (lane64 == 0) red[w64] = v;
    }
    __syncthreads();
    if (tid == 0) {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) ss += red[i];
      rrms_s = rsqrtf(ss / (float)HD + p.eps);
    }
    __syncthreads();
    if (tid < HD) {
      const float xv = to_f(src[tid]);
      float y = xv * (rrms_s) * (1.0f + to_f(nwgt[tid]));
      buf[tid] = from_f(y);  // GemmaRMSNorm bf16 boundary
    }
    __syncthreads();
    const int pos = p.positions[m];
    if (is_q) {
      // Partial NeoX RoPE: rotary_dim=64 (pair i, i+32), tail 64..255 unchanged.
      if (tid < ROTDIM / 2) {
        const int i = tid;
        const float inv = powf(p.theta, -2.0f * (float)i / (float)ROTDIM);
        const float ang = (float)pos * inv;
        const float c = cosf(ang), s = sinf(ang);
        const float x1 = to_f(buf[i]), x2 = to_f(buf[i + ROTDIM / 2]);
        p.q_out[((size_t)m * NH + h) * HD + i] = from_f(x1 * c - x2 * s);
        p.q_out[((size_t)m * NH + h) * HD + i + ROTDIM / 2] = from_f(x2 * c + x1 * s);
      } else if (tid >= ROTDIM && tid < HD) {
        p.q_out[((size_t)m * NH + h) * HD + tid] = buf[tid];
      }
      if (tid < HD) p.gate_out[((size_t)m * NH + h) * HD + tid] = src[HD + tid];
    } else {
      if (tid < ROTDIM / 2) {
        const int i = tid;
        const float inv = powf(p.theta, -2.0f * (float)i / (float)ROTDIM);
        const float ang = (float)pos * inv;
        const float c = cosf(ang), s = sinf(ang);
        const float x1 = to_f(buf[i]), x2 = to_f(buf[i + ROTDIM / 2]);
        buf[i] = from_f(x1 * c - x2 * s);
        buf[i + ROTDIM / 2] = from_f(x2 * c + x1 * s);
      }
      __syncthreads();
      const int slot = p.slot_mapping[m];
      const int page = slot / p.page_size, off = slot - page * p.page_size;
      if (slot >= 0 && page < p.num_pages && tid < HD) {
        const size_t base = (size_t)slot * (size_t)(p.kv_stride > 0 ? p.kv_stride : HD);
        p.k_cache[base + tid] = buf[tid];
        p.v_cache[base + tid] = src[HD + tid];
      }
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void prepare_body_dispatch(const Params& p, int cta, int tid) {
  switch (p.M) {
    case 1: prepare_body_t<1>(p, cta, tid); break;
    case 2: prepare_body_t<2>(p, cta, tid); break;
    case 3: prepare_body_t<3>(p, cta, tid); break;
    default: prepare_body_t<4>(p, cta, tid); break;
  }
}
template<int MT>
__global__ __launch_bounds__(NTHR, 1) void prepare_kernel(Params p) {
  prepare_body_t<MT>(p, blockIdx.x, threadIdx.x);
}
}  // namespace q4qsap

extern "C" int q4_qsa_prepare_launch(const void* ps, void* stream) {
  q4qsap::Params p = *reinterpret_cast<const q4qsap::Params*>(ps);
  if (p.M < 1 || p.M > q4qsap::MAXM || p.page_size < 1) return -4;
  switch (p.M) {
    case 1: q4qsap::prepare_kernel<1><<<q4qsap::NCTA, q4qsap::NTHR, 0, (hipStream_t)stream>>>(p); break;
    case 2: q4qsap::prepare_kernel<2><<<q4qsap::NCTA, q4qsap::NTHR, 0, (hipStream_t)stream>>>(p); break;
    case 3: q4qsap::prepare_kernel<3><<<q4qsap::NCTA, q4qsap::NTHR, 0, (hipStream_t)stream>>>(p); break;
    default: q4qsap::prepare_kernel<4><<<q4qsap::NCTA, q4qsap::NTHR, 0, (hipStream_t)stream>>>(p); break;
  }
  return (int)hipGetLastError();
}
