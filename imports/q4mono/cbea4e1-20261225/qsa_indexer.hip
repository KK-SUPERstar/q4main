// qsa_indexer.hip — persistent QSA indexer:
//   index_qk_proj GEMV -> q GemmaRMSNorm + partial NeoX RoPE(64)
//   raw key ring store -> 4-token group pooling -> k GemmaRMSNorm + RoPE(first_pos)
//   -> compressed key cache write -> paged MQA score (4 heads, ReLU sum)
//   -> bitonic top-k blocks -> expand to 2051 token indices.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <math.h>
#include "mono_runtime.cuh"

namespace q4qsai {
constexpr int NCTA = 240, NTHR = 512, MAXM = 4;
constexpr int HIDDEN = 2048, NHEADS = 4, HD = 128, ROTDIM = 64;
constexpr int QK_N = (NHEADS + 1) * HD;  // 640
constexpr int COMPRESS_RATIO = 4, TOKEN_TOPK = 2048, BLOCK_TOPK = 512;
constexpr int OUTW = TOKEN_TOPK + COMPRESS_RATIO - 1;  // 2051
constexpr int MAXCOLS = 2048, MAXSORT = 2048;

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
  const uint16_t* x;            // [M, 2048]
  const uint16_t* w_qk;         // [640, 2048] replicated index_qk_proj
  const uint16_t* q_ln_w;       // [128]
  const uint16_t* k_ln_w;       // [128]
  const int* positions;         // [M] logical positions (end positions per token row)
  const int* req_ids;           // [M] token_to_req
  const int* seq_lens;          // [num_reqs]
  const int* query_start_loc;   // [num_reqs+1]
  const int* block_table;       // [num_reqs, PTW] logical compressed page -> physical page
  uint16_t* comp_cache;         // [num_pages, page_size, 128]
  uint16_t* ring;               // [num_reqs, RING, 128] raw key state ring
  const int* comp_slots;        // [M] physical slot of completed group or -1
  int* out_indices;             // [M, 2051]
  uint16_t* q_out;              // [M, 4, 128] (debug / downstream)
  uint16_t* qk_tmp;             // [M, 640] projected q/k temp
  uint16_t* pooled_dbg;         // [M, 128] (debug, optional)
  float* logits;                // [M, MAXCOLS]
  uint64_t* sort_keys;          // [M, sort_n]
  int* sync_cnt;
  int* sync_rel;
  int M;
  int num_pages;
  int page_size;
  int PTW;
  int num_reqs;
  int RING;
  int cols;                     // capacity = PTW * page_size
  int sort_n;                   // power of two >= cols, <= 2048
  float eps;
  float theta;
};

__device__ __forceinline__ void reduce2(float v, int tid, float* red, float* out, int wave) {
  // sum over tid < 128 (two 64-wide waves)
  if (wave < 2) {
    v = wave_sum(v);
    if ((tid & 63) == 0) red[wave] = v;
  }
  __syncthreads();
  if (tid == 0) *out = red[0] + red[1];
  __syncthreads();
}

// partial NeoX RoPE on buf[0..127] in-place (rotary dim 64 -> pairs i, i+32)
__device__ __forceinline__ void rope64_inplace(uint16_t* buf, int tid, int pos, float theta) {
  if (tid < ROTDIM / 2) {
    const int i = tid;
    const float inv = powf(theta, -2.0f * (float)i / (float)ROTDIM);
    const float ang = (float)pos * inv;
    const float c = cosf(ang), s = sinf(ang);
    const float x1 = to_f(buf[i]), x2 = to_f(buf[i + ROTDIM / 2]);
    buf[i] = from_f(x1 * c - x2 * s);
    buf[i + ROTDIM / 2] = from_f(x2 * c + x1 * s);
  }
}

__global__ __launch_bounds__(NTHR, 1) void indexer_kernel(Params p) {
  const int cta = blockIdx.x, tid = threadIdx.x;
  const int w64 = tid >> 6, lane64 = tid & 63;
  const int M = p.M;
  extern __shared__ float sh[];  // red[8], rrms_s, plus uint16 buf[128] at offset 16
  float* red = sh;
  float* rrms_s = sh + 8;
  uint16_t* buf = reinterpret_cast<uint16_t*>(sh + 16);
  uint16_t* buf2 = reinterpret_cast<uint16_t*>(sh + 16 + 64);  // 128 bf16 = 256B = 64 floats

  // ---- S0: index_qk_proj GEMV [640, 2048], wave-per-row ----
  {
    const int gw = cta * 8 + w64, nw = NCTA * 8;
    for (int n = gw; n < QK_N; n += nw) {
      const uint4* wv = reinterpret_cast<const uint4*>(p.w_qk + (size_t)n * HIDDEN);
      float acc[MAXM];
#pragma unroll
      for (int m = 0; m < MAXM; ++m) acc[m] = 0.f;
      for (int k = lane64; k < (HIDDEN >> 3); k += 64) {
        uint4 w4 = wv[k];
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w4);
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
          if (m < M) {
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
      }
#pragma unroll
      for (int m = 0; m < MAXM; ++m) {
        if (m < M) {
          float a = wave_sum(acc[m]);
          if (lane64 == 0) p.qk_tmp[(size_t)m * QK_N + n] = from_f(a);
        }
      }
    }
  }
  q4rt::grid_barrier_auto(p.sync_cnt, p.sync_rel, cta, NCTA);

  // ---- S1: q norm+rope, raw key ring store, pool + k norm+rope + cache store ----
  const int ntasks = M * (NHEADS + 1);
  for (int task = cta; task < ntasks; task += NCTA) {
    const int m = task / (NHEADS + 1), part = task - m * (NHEADS + 1);
    const int req = p.req_ids[m];
    const int pos = p.positions[m];
    if (part < NHEADS) {
      const uint16_t* src = p.qk_tmp + (size_t)m * QK_N + part * HD;
      float sq = 0.f;
      if (tid < HD) { float v = to_f(src[tid]); sq = v * v; }
      reduce2(sq, tid, red, rrms_s, w64);
      if (tid == 0) *rrms_s = rsqrtf(*rrms_s / (float)HD + p.eps);
      __syncthreads();
      if (tid < HD) {
        float y = to_f(src[tid]) * (*rrms_s) * (1.0f + to_f(p.q_ln_w[tid]));
        buf[tid] = from_f(y);
      }
      __syncthreads();
      rope64_inplace(buf, tid, pos, p.theta);
      __syncthreads();
      if (tid < HD) p.q_out[((size_t)m * NHEADS + part) * HD + tid] = buf[tid];
      // NOTE: src aliases q_out temp region; overwriting q_out[m,head] overwrites
      // temp qk rows only for earlier offsets? For part h, dst offset = h*128,
      // temp src offset = 512 + h*128. They do not overlap until part==4.
      __syncthreads();
    } else {
      // raw token_k = temp q_out[m, 512 + d]
      const uint16_t* raw = p.qk_tmp + (size_t)m * QK_N + NHEADS * HD;
      if (tid < HD) {
        // store raw key in ring at pos % RING
        if (req >= 0 && req < p.num_reqs && pos >= 0) {
          const int rs = pos % p.RING;
          p.ring[((size_t)req * p.RING + rs) * HD + tid] = raw[tid];
        }
      }
      const int cslot = p.comp_slots[m];
      if (cslot >= 0 && pos >= COMPRESS_RATIO - 1 && req >= 0 && req < p.num_reqs) {
        const int qstart = p.query_start_loc[req], qend = p.query_start_loc[req + 1];
        float acc = 0.f;
        if (tid < HD) {
          for (int go = 0; go < COMPRESS_RATIO; ++go) {
            const int gp = pos - (COMPRESS_RATIO - 1 - go);
            const int raw_row = m - (pos - gp);  // == qstart + gp - chunk_start
            bool use_raw = (raw_row >= qstart && raw_row < qend && raw_row >= 0 && raw_row < M);
            float kv;
            if (use_raw) {
              kv = to_f(p.qk_tmp[(size_t)raw_row * QK_N + NHEADS * HD + tid]);
            } else {
              const int rs = ((gp % p.RING) + p.RING) % p.RING;
              kv = to_f(p.ring[((size_t)req * p.RING + rs) * HD + tid]);
            }
            acc += kv;
          }
        }
        __syncthreads();
        float sq = 0.f;
        const uint16_t pooled_bf = (tid < HD) ? from_f(acc / (float)COMPRESS_RATIO) : (uint16_t)0;
        if (tid < HD) {
          float pv = to_f(pooled_bf);
          sq = pv * pv;
          if (p.pooled_dbg) p.pooled_dbg[(size_t)m * HD + tid] = pooled_bf;
        }
        reduce2(sq, tid, red, rrms_s, w64);
        if (tid == 0) *rrms_s = rsqrtf(*rrms_s / (float)HD + p.eps);
        __syncthreads();
        if (tid < HD) {
          float y = to_f(pooled_bf) * (*rrms_s) * (1.0f + to_f(p.k_ln_w[tid]));
          buf[tid] = from_f(y);
        }
        __syncthreads();
        rope64_inplace(buf, tid, pos - (COMPRESS_RATIO - 1), p.theta);
        __syncthreads();
        const int page = cslot / p.page_size, off = cslot - page * p.page_size;
        if (tid < HD && page >= 0 && page < p.num_pages) {
          p.comp_cache[((size_t)page * p.page_size + off) * HD + tid] = buf[tid];
        }
      }
      __syncthreads();
    }
  }
  // restore q_out corruption check: temp qk used offsets 512..639 (part4 source),
  // q heads write offsets 0..511; no overlap with 512..639.
  q4rt::grid_barrier_auto(p.sync_cnt, p.sync_rel, cta, NCTA);

  // ---- S2: paged MQA score: sum_h max(q_h . k_c, 0) / sqrt(128) ----
  {
    const int nw = NCTA * 8;
    const int total = M * p.cols;
    for (int task = cta * 8 + w64; task < total; task += nw) {
      const int m = task / p.cols, col = task - m * p.cols;
      const int req = p.req_ids[m];
      const int pos = p.positions[m];
      float partial = 0.f;
      bool valid = (req >= 0 && req < p.num_reqs && col < p.cols);
      float kval0 = 0.f, kval1 = 0.f;
      if (valid) {
        const int safe_req = req;
        const int seq_len = p.seq_lens[safe_req];
        const int visible = min(min((pos + 1) / COMPRESS_RATIO, seq_len / COMPRESS_RATIO), p.cols);
        valid = col < visible;
        if (valid) {
          const int lpage = col / p.page_size, off = col - lpage * p.page_size;
          if (lpage < p.PTW) {
            const int pp = p.block_table[safe_req * p.PTW + lpage];
            if (pp >= 0 && pp < p.num_pages) {
              const size_t base = ((size_t)pp * p.page_size + off) * HD;
              kval0 = to_f(p.comp_cache[base + lane64]);
              kval1 = to_f(p.comp_cache[base + lane64 + 64]);
            } else valid = false;
          } else valid = false;
        }
      }
      if (valid) {
        float sc = 0.f;
#pragma unroll
        for (int h = 0; h < NHEADS; ++h) {
          const size_t qb = ((size_t)m * NHEADS + h) * HD;
          float d = to_f(p.q_out[qb + lane64]) * kval0 + to_f(p.q_out[qb + lane64 + 64]) * kval1;
          d = wave_sum(d);
          sc += fmaxf(d, 0.f);
        }
        partial = sc * rsqrtf((float)HD);
      }
      if (lane64 == 0) {
        p.logits[(size_t)m * p.cols + col] = valid ? partial : -1.0e30f;
      }
    }
  }
  q4rt::grid_barrier_auto(p.sync_cnt, p.sync_rel, cta, NCTA);

  // ---- S3: per-row bitonic top-k + expand ----
  if (cta >= M) return;
  const int m = cta;
  uint64_t* keys = p.sort_keys + (size_t)m * p.sort_n;
  for (int i = tid; i < p.sort_n; i += NTHR) {
    uint64_t key = 0;
    if (i < p.cols) {
      float v = p.logits[(size_t)m * p.cols + i];
      if (v > -1.0e20f) {
        uint32_t bits = __float_as_uint(v);
        key = ((uint64_t)bits << 32) | (uint64_t)(0xFFFFFFFFu - (uint32_t)i);
      }
    }
    keys[i] = key;
  }
  __syncthreads();
  // bitonic sort descending on keys[0..sort_n)
  for (int k = 2; k <= p.sort_n; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int pair = tid; pair < (p.sort_n >> 1); pair += NTHR) {
        const int block = pair / j;
        const int off = pair - block * j;
        const int i = block * (j << 1) + off;
        const int ixj = i + j;
        uint64_t a = keys[i], b = keys[ixj];
        const bool ascending = ((i & k) == 0);  // standard bitonic ascending direction
        // we want overall descending: swap condition inverted
        if (ascending) {
          if (a < b) { keys[i] = b; keys[ixj] = a; }
        } else {
          if (a > b) { keys[i] = b; keys[ixj] = a; }
        }
      }
      __syncthreads();
    }
  }
  // expand to token indices
  const int req = p.req_ids[m];
  const int pos = p.positions[m];
  const int seq_len = (req >= 0 && req < p.num_reqs) ? p.seq_lens[req] : 0;
  const int complete_blocks = min(min((pos + 1) / COMPRESS_RATIO, seq_len / COMPRESS_RATIO), BLOCK_TOPK);
  const int expanded_count = complete_blocks * COMPRESS_RATIO;
  const int tail_start = ((pos + 1) / COMPRESS_RATIO) * COMPRESS_RATIO;
  const int tail_count = (pos + 1) - tail_start;
  for (int col = tid; col < OUTW; col += NTHR) {
    int tok = -1;
    if (col < expanded_count) {
      const int rank = col / COMPRESS_RATIO;
      const uint64_t key = keys[rank];
      if (key != 0) {
        const int block = (int)(0xFFFFFFFFu - (uint32_t)(key & 0xFFFFFFFFu));
        const int t = block * COMPRESS_RATIO + (col % COMPRESS_RATIO);
        if (t >= 0 && t < seq_len) tok = t;
      }
    } else {
      const int toff = col - expanded_count;
      if (col >= expanded_count && toff < tail_count && toff < COMPRESS_RATIO - 1) {
        const int t = tail_start + toff;
        if (t >= 0 && t < seq_len) tok = t;
      }
    }
    p.out_indices[(size_t)m * OUTW + col] = tok;
  }
}
}  // namespace q4qsai

extern "C" int q4_qsa_indexer_launch(const void* ps, void* stream) {
  q4qsai::Params p = *reinterpret_cast<const q4qsai::Params*>(ps);
  if (p.M < 1 || p.M > q4qsai::MAXM || p.cols < 1 || p.cols > q4qsai::MAXCOLS) return -4;
  if (p.sort_n < p.cols || p.sort_n > q4qsai::MAXSORT || (p.sort_n & (p.sort_n - 1))) return -4;
  if (p.page_size < 1 || p.PTW < 1 || p.RING < q4qsai::COMPRESS_RATIO) return -4;
  const size_t shmem = 16 * sizeof(float) + 2 * 128 * sizeof(uint16_t);
  q4qsai::indexer_kernel<<<q4qsai::NCTA, q4qsai::NTHR, shmem, (hipStream_t)stream>>>(p);
  return (int)hipGetLastError();
}
