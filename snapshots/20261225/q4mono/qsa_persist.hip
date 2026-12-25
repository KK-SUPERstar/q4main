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
  bf16* out;                // [M, NH, HD]
  float* partial;           // [M, MAXSPLITS, NH, HD]
  float* lse;               // [M, MAXSPLITS, NH]
  int* sync_cnt;
  int* sync_rel;
  int M;
  int topk;
  int num_pages;
  int page_size;
  int page_table_width;
  int num_req;
  float sm_scale;           // 1/sqrt(HD)
  float sm_scale_log2;      // sm_scale * log2(e)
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
  if (row < p.M && warp < 8) {
    const int req = p.token_to_req[row];
    const int seq = (p.seq_lens && req >= 0 && req < p.num_req) ? p.seq_lens[req] : 0x7fffffff;
    int start = (int)((long long)split * p.topk / splits);
    int end = (int)((long long)(split + 1) * p.topk / splits);
    for (int pass = 0; pass < 2; ++pass) {
      int head = warp * 2 + pass;
      if (head >= NH) continue;
      const uint16_t* qrow = reinterpret_cast<const uint16_t*>(p.q) + ((size_t)row * NH + head) * HD;
      float qv[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) qv[i] = bf2f(qrow[lane + 64 * i]);
      float mx = -1.0e30f, l = 0.0f;
      float acc[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] = 0.0f;
      if (req >= 0 && req < p.num_req) {
        const int* idxrow = p.indices + (size_t)row * p.topk;
        for (int t = start; t < end; ++t) {
          int tok = idxrow[t];
          if (tok < 0 || tok >= seq) continue;
          int lpage = tok / p.page_size;
          int off = tok - lpage * p.page_size;
          if (lpage >= p.page_table_width) continue;
          int page = p.block_table[(size_t)req * p.page_table_width + lpage];
          if (page < 0 || page >= p.num_pages) continue;
          const uint16_t* kp = reinterpret_cast<const uint16_t*>(p.k_cache) + ((size_t)page * p.page_size + off) * HD;
          float s = 0.0f;
          #pragma unroll
          for (int i = 0; i < 4; ++i) s += qv[i] * bf2f(kp[lane + 64 * i]);
          s = warp_sum(s) * p.sm_scale_log2;
          float nm = fmaxf(mx, s);
          float alpha = (mx <= -1.0e29f) ? 0.0f : exp2f(mx - nm);
          float prob = exp2f(s - nm);
          const uint16_t* vp = reinterpret_cast<const uint16_t*>(p.v_cache) + ((size_t)page * p.page_size + off) * HD;
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            acc[i] = acc[i] * alpha + prob * bf2f(vp[lane + 64 * i]);
          }
          l = l * alpha + prob;
          mx = nm;
        }
      }
      size_t poff = (((size_t)row * MAXSPLITS + split) * NH + head) * HD;
      size_t loff = ((size_t)row * MAXSPLITS + split) * NH + head;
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
  int mrow = cta / NH;
  int mhead = cta - mrow * NH;
  if (mrow < p.M && tid < HD) {
    float mx = -1.0e30f;
    for (int s = 0; s < splits; ++s) {
      float lv = p.lse[((size_t)mrow * MAXSPLITS + s) * NH + mhead];
      mx = fmaxf(mx, lv);
    }
    float denom = 0.0f;
    float sum = 0.0f;
    if (mx > -1.0e29f) {
      for (int s = 0; s < splits; ++s) {
        float lv = p.lse[((size_t)mrow * MAXSPLITS + s) * NH + mhead];
        float w = exp2f(lv - mx);
        denom += w;
        sum += w * p.partial[(((size_t)mrow * MAXSPLITS + s) * NH + mhead) * HD + tid];
      }
    }
    reinterpret_cast<uint16_t*>(p.out)[((size_t)mrow * NH + mhead) * HD + tid] = f2bf(denom > 0.0f ? sum / denom : 0.0f);
  }
}
}  // namespace q4qsa

extern "C" int q4_qsa_persist_launch(const void* ps, void* st) {
  q4qsa::Params p = *reinterpret_cast<const q4qsa::Params*>(ps);
  if (p.M < 1 || p.M > q4qsa::MAXM || p.topk < 1 || p.page_size < 1) return -4;
  q4qsa::qsa_seg_kernel<<<q4qsa::NCTA, q4qsa::NTHR, 0, (hipStream_t)st>>>(p);
  return (int)hipGetLastError();
}
