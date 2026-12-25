// qsa_persist.hip — persistent 240-CTA QSA sparse paged MQA attention segment.
// Stage 0: (row, split) tasks across 240 CTAs; 16 warps = 16 query heads, split-K over TOPK indices.
// Stage 1: grid barrier + merge splits to output. Works on production geometry
// (num_query_heads=16, kv_heads=1, head_dim=256, page_size/block table explicit).
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>
#include <math.h>
#include "mono_runtime.cuh"

namespace q4qsa {
using bf16 = hip_bfloat16;
constexpr int NCTA = 240;
constexpr int NTHR = 512;
constexpr int NH = 16;
constexpr int HD = 256;
constexpr int MAXM = 4;
constexpr int MAXSPLITS = 240;

struct Params {
  const bf16* q;            // [M, NH, HD]
  const bf16* k_cache;      // [num_pages, page_size, HD]
  const bf16* v_cache;      // [num_pages, page_size, HD]
  const int* indices;       // [M, topk], -1 invalid
  const int* block_table;   // [num_req, page_table_width]
  const int* token_to_req;  // [M]
  const int* seq_lens;      // [num_req], optional
  bf16* out;                // [M, nh, HD] attention core output
  const bf16* gate;         // [M, nh, HD] pre-sigmoid output gate
  const bf16* w_o;          // [2048, qdim] row-major local o_proj
  bf16* gated;              // [M, qdim] temp
  bf16* out_final;          // [M, 2048] local partial
  float* partial;           // [M, MAXSPLITS, NH, HD]
  float* lse;               // [M, MAXSPLITS, nh]
  int* sync_cnt;
  int* sync_rel;
  int M;
  int nh;
  int qdim;
  int topk;
  int num_pages;
  int page_size;
  int page_table_width;
  int num_req;
  float sm_scale;           // 1/sqrt(HD)
  float sm_scale_log2;      // sm_scale * log2(e)
  int kv_stride;            // elements per token slot; 0 => HD contiguous, 512 => interleaved K/V
};

__device__ __forceinline__ float bf2f(uint16_t u){ return __uint_as_float((uint32_t)u << 16); }
__device__ __forceinline__ uint16_t f2bf(float x){ uint32_t u=__float_as_uint(x); u += 0x7fffU + ((u>>16)&1U); return (uint16_t)(u>>16); }
__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int o = 32; o; o >>= 1) v += __shfl_xor(v, o, 64);
  return v;
}

__global__ __launch_bounds__(NTHR, 1)
void qsa_seg_kernel(Params p) {
  const int cta = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 6;
  const int lane = tid & 63;
  int splits = NCTA / p.M;
  if (splits > MAXSPLITS) splits = MAXSPLITS;
  if (splits < 1) splits = 1;
  // Stage 0: split-K attention over topk indices (one CTA per row,split; one warp per head).
  int task = cta;
  int row = task / splits;
  int split = task - row * splits;
  if (row < p.M) {
    const int req = p.token_to_req[row];
    const int seq = (p.seq_lens && req >= 0 && req < p.num_req) ? p.seq_lens[req] : 0x7fffffff;
    // round-robin over topk slots so short-context valid prefixes spread across all CTAs
    // (contiguous chunks leave most CTAs idle when only the first ~seq tokens are valid).
    for (int head = warp; head < p.nh; head += 8) {
      const uint16_t* qrow = reinterpret_cast<const uint16_t*>(p.q) + ((size_t)row * p.nh + head) * HD;
      float qv[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) qv[i] = bf2f(qrow[lane + 64 * i]);
      float mx = -1.0e30f, l = 0.0f;
      float acc[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] = 0.0f;
      if (req >= 0 && req < p.num_req) {
        const int* idxrow = p.indices + (size_t)row * p.topk;
        for (int t = split; t < p.topk; t += splits) {
          int tok = idxrow[t];
          if (tok < 0 || tok >= seq) continue;
          int lpage = tok / p.page_size;
          int off = tok - lpage * p.page_size;
          if (lpage >= p.page_table_width) continue;
          int page = p.block_table[(size_t)req * p.page_table_width + lpage];
          if (page < 0 || page >= p.num_pages) continue;
          const size_t kvs = (size_t)(p.kv_stride > 0 ? p.kv_stride : HD);
          const uint16_t* kp = reinterpret_cast<const uint16_t*>(p.k_cache) + ((size_t)page * p.page_size + off) * kvs;
          float s = 0.0f;
          #pragma unroll
          for (int i = 0; i < 4; ++i) s += qv[i] * bf2f(kp[lane + 64 * i]);
          s = warp_sum(s) * p.sm_scale_log2;
          float nm = fmaxf(mx, s);
          float alpha = (mx <= -1.0e29f) ? 0.0f : exp2f(mx - nm);
          float prob = exp2f(s - nm);
          const uint16_t* vp = reinterpret_cast<const uint16_t*>(p.v_cache) + ((size_t)page * p.page_size + off) * kvs;
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            acc[i] = acc[i] * alpha + prob * bf2f(vp[lane + 64 * i]);
          }
          l = l * alpha + prob;
          mx = nm;
        }
      }
      const size_t rh = (size_t)row * p.nh + head;
      const size_t poff = (rh * MAXSPLITS + split) * HD;
      const size_t loff = rh * MAXSPLITS + split;
      if (l > 0.0f) {
        float inv = 1.0f / l;
        #pragma unroll
        for (int i = 0; i < 4; ++i) p.partial[poff + lane + 64 * i] = acc[i] * inv;
        if (lane == 0) p.lse[loff] = mx + log2f(l);
      } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) p.partial[poff + lane + 64 * i] = 0.0f;
        if (lane == 0) p.lse[loff] = -1.0e30f;
      }
    }
  }
  __threadfence();
  __syncthreads();
  // Stage 1: grid barrier then merge splits; CTA i handles (row=i/NH, head=i%NH).
  q4rt::grid_barrier_auto(p.sync_cnt, p.sync_rel, cta, NCTA);
  int mrow = cta / p.nh;
  int mhead = cta - mrow * p.nh;
  if (mrow < p.M && tid < HD) {
    const size_t rh = (size_t)mrow * p.nh + mhead;
    const float* lse_row = p.lse + rh * MAXSPLITS;
    const float* part_row = p.partial + rh * MAXSPLITS * HD + tid;
    float mx = -1.0e30f;
    int s = 0;
    for (; s + 4 <= splits; s += 4) {
      float l0 = lse_row[s], l1 = lse_row[s + 1], l2 = lse_row[s + 2], l3 = lse_row[s + 3];
      mx = fmaxf(mx, fmaxf(fmaxf(l0, l1), fmaxf(l2, l3)));
    }
    for (; s < splits; ++s) mx = fmaxf(mx, lse_row[s]);
    float denom = 0.0f, sum = 0.0f;
    if (mx > -1.0e29f) {
      s = 0;
      for (; s + 4 <= splits; s += 4) {
        float l0 = lse_row[s], l1 = lse_row[s + 1], l2 = lse_row[s + 2], l3 = lse_row[s + 3];
        float v0 = part_row[(size_t)s * HD], v1 = part_row[(size_t)(s + 1) * HD];
        float v2 = part_row[(size_t)(s + 2) * HD], v3 = part_row[(size_t)(s + 3) * HD];
        float w0 = exp2f(l0 - mx), w1 = exp2f(l1 - mx), w2 = exp2f(l2 - mx), w3 = exp2f(l3 - mx);
        denom += (w0 + w1) + (w2 + w3);
        sum += w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3;
      }
      for (; s < splits; ++s) {
        float lv = lse_row[s];
        float w = exp2f(lv - mx);
        denom += w;
        sum += w * part_row[(size_t)s * HD];
      }
    }
    reinterpret_cast<uint16_t*>(p.out)[rh * HD + tid] = f2bf(denom > 0.0f ? sum / denom : 0.0f);
  }
  q4rt::grid_barrier_auto(p.sync_cnt, p.sync_rel, cta, NCTA);
  // Tail S0: output sigmoid gate (bf16 boundary matches production torch).
  const int g = cta * NTHR + tid, ng = NCTA * NTHR;
  const int nelem = p.M * p.qdim;
  for (int idx = g; idx < nelem; idx += ng) {
    const int m = idx / p.qdim, k = idx - m * p.qdim;
    const float av = bf2f(reinterpret_cast<const uint16_t*>(p.out)[(size_t)m * p.qdim + k]);
    const float gv = 1.0f / (1.0f + __expf(-bf2f(reinterpret_cast<const uint16_t*>(p.gate)[(size_t)m * p.qdim + k])));
    reinterpret_cast<uint16_t*>(p.gated)[(size_t)m * p.qdim + k] = f2bf(av * gv);
  }
  q4rt::grid_barrier_auto(p.sync_cnt, p.sync_rel, cta, NCTA);
  // Tail S1: o_proj local partial; one wave64 per output row n, weight row read once for all M tokens.
  const int nvec = p.qdim >> 3;  // 256 uint4 per row
  const int wtasks = 2048;       // qdim == 2048
  const int gw = cta * 8 + (tid >> 6), nw = NCTA * 8;
  const int lane64 = tid & 63;
  for (int n = gw; n < wtasks; n += nw) {
    const uint4* wv = reinterpret_cast<const uint4*>(p.w_o + (size_t)n * p.qdim);
    uint4 ws[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) ws[k] = wv[lane64 + k * 64];
    for (int m = 0; m < p.M; ++m) {
      const uint4* xv = reinterpret_cast<const uint4*>(p.gated + (size_t)m * p.qdim);
      float a0 = 0.f, a1 = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint4 w4 = ws[k];
        const uint4 x4 = xv[lane64 + k * 64];
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w4);
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(&x4);
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
          a0 = fmaf(bf2f(wp[j]), bf2f(xp[j]), a0);
          a1 = fmaf(bf2f(wp[j + 1]), bf2f(xp[j + 1]), a1);
        }
      }
      float a = a0 + a1;
#pragma unroll
      for (int o = 32; o; o >>= 1) a += __shfl_xor(a, o, 64);
      if (lane64 == 0) reinterpret_cast<uint16_t*>(p.out_final)[(size_t)m * 2048 + n] = f2bf(a);
    }
  }
}
}  // namespace q4qsa

extern "C" int q4_qsa_core_tail_launch(const void* ps, void* st) {
  q4qsa::Params p = *reinterpret_cast<const q4qsa::Params*>(ps);
  if (p.M < 1 || p.M > q4qsa::MAXM || p.topk < 1 || p.page_size < 1 || p.nh < 1 || p.nh > q4qsa::NH || p.qdim != p.nh * q4qsa::HD) return -4;
  q4qsa::qsa_seg_kernel<<<q4qsa::NCTA, q4qsa::NTHR, 0, (hipStream_t)st>>>(p);
  return (int)hipGetLastError();
}
