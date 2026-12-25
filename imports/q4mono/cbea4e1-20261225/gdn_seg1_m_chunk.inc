// gdn_seg1_m.hip — Qwen4 gfx936 Monokernel GDN 段（pre-RCCL），支持 M=1..4（MTP K=2 verify M=3）
// 语义：顺序处理 M 个 token 的 conv1d + delta-rule scan；输出全部 M 行的 core/norm/out_partial，
// 但状态（conv_state/ssm_state）只提交前 `accepted` 个 token 的结果 —— 被拒绝草稿的副作用丢弃，
// 即 MTP 回滚语义（accepted=1 时等价于只前进首 token）。
// 分段：S0 qkvz/ba GEMV(M 行复用权重) -> S2 conv1d+SiLU -> S3 scan -> S4 norm(gate) -> S5 out_proj 局部和。
// 80 CTA x 512 threads；arrival-counter epoch barrier；无跨卡归约（保留 RCCL 边界）。
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>
#include "mono_runtime.cuh"

namespace q4mono {
using bf16 = hip_bfloat16;
__device__ __forceinline__ float bf16_to_f(uint16_t u){return __uint_as_float((uint32_t)u<<16);}
constexpr int NCTA = 240;
constexpr int NTHR = 512;
constexpr int MAXM = 4;
constexpr int HIDDEN = 2048;
constexpr int KEY_DIM = 1024;
constexpr int VAL_DIM = 2048;
constexpr int HV = 16;
constexpr int HD = 128;
constexpr int QKVZ_N = 6144;
constexpr int QKV_N = 4096;
constexpr int BA_N = 32;

__device__ __forceinline__ float silu_f(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float softplus_f(float x) { return x <= 20.f ? logf(1.f + __expf(x)) : x; }

// 8 rows/CTA-step；warp(64) 负责 1 行；同一权重行复用给 M 个 token
__device__ __forceinline__ void gemv_m(const bf16* __restrict__ x, const bf16* __restrict__ W,
                                       bf16* __restrict__ out, int N, int K, int M,
                                       int cta, int tid, int ld_out) {
  const int warp = tid >> 6, lane = tid & 63;
  const int ntiles = (N + 7) >> 3;
  for (int tile = cta; tile < ntiles; tile += NCTA) {
    const int row = (tile << 3) + warp;
    if (row < N) {
      const bf16* wr = W + (size_t)row * K;
      // prefetch next tile's weight row into L2 while computing this row
      const int next_tile = tile + NCTA, next_row = (next_tile << 3) + warp;
      if (next_row < N) q4rt::prefetch_l2(W + (size_t)next_row * K + lane * 32, 64);
      float a0[MAXM], a1[MAXM];
      #pragma unroll
      for (int t = 0; t < MAXM; ++t) { a0[t] = 0.f; a1[t] = 0.f; }
      const int nvec = K >> 3;
      const uint4* wv = reinterpret_cast<const uint4*>(wr);
      for (int i = lane; i < nvec; i += 64) {
        uint4 w4 = wv[i];
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w4);
        #pragma unroll
        for (int t = 0; t < MAXM; ++t) {
          if (t < M) {
            uint4 x4 = reinterpret_cast<const uint4*>(x + (size_t)t * K)[i];
            const uint16_t* xp = reinterpret_cast<const uint16_t*>(&x4);
            #pragma unroll
            for (int j = 0; j < 8; j += 2) {
              a0[t] = fmaf(bf16_to_f(wp[j]), bf16_to_f(xp[j]), a0[t]);
              a1[t] = fmaf(bf16_to_f(wp[j+1]), bf16_to_f(xp[j+1]), a1[t]);
            }
          }
        }
      }
      #pragma unroll
      for (int t = 0; t < MAXM; ++t) {
        if (t < M) {
          float a = a0[t] + a1[t];
          #pragma unroll
          for (int off = 32; off > 0; off >>= 1) a += __shfl_xor(a, off, 64);
          if (lane == 0) out[(size_t)t * ld_out + row] = bf16(a);
        }
      }
    }
  }
}

// Chunked LDS-cached GEMV: processes K in 512-element chunks with 4KB shared.
__device__ __forceinline__ void gemv_m_chunk(const bf16* __restrict__ x, const bf16* __restrict__ W,
                                             bf16* __restrict__ out, int N, int K, int M,
                                             int cta, int tid, int ld_out, bf16* sx) {
  const int warp = tid >> 6, lane = tid & 63;
  const int ntiles = (N + 7) >> 3;
  const int nvec = K >> 3;
  constexpr int CHUNK = 64;
  for (int tile = cta; tile < ntiles; tile += NCTA) {
    const int row = (tile << 3) + warp;
    float acc[MAXM];
    #pragma unroll
    for (int t = 0; t < MAXM; ++t) acc[t] = 0.f;
    for (int c0 = 0; c0 < nvec; c0 += CHUNK) {
      const int cu = (nvec - c0 < CHUNK) ? (nvec - c0) : CHUNK;
      for (int idx = tid; idx < M * cu; idx += NTHR) {
        const int tm = idx / cu, ci = idx - tm * cu;
        reinterpret_cast<uint4*>(sx)[tm * CHUNK + ci] =
            reinterpret_cast<const uint4*>(x + (size_t)tm * K)[c0 + ci];
      }
      __syncthreads();
      if (row < N && lane < cu) {
        uint4 w4 = reinterpret_cast<const uint4*>(W + (size_t)row * K)[c0 + lane];
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w4);
        #pragma unroll
        for (int t = 0; t < MAXM; ++t) {
          if (t < M) {
            uint4 x4 = reinterpret_cast<const uint4*>(sx)[t * CHUNK + lane];
            const uint16_t* xp = reinterpret_cast<const uint16_t*>(&x4);
            #pragma unroll
            for (int j = 0; j < 8; j += 2) {
              acc[t] = fmaf(bf16_to_f(wp[j]), bf16_to_f(xp[j]), acc[t]);
              acc[t] = fmaf(bf16_to_f(wp[j+1]), bf16_to_f(xp[j+1]), acc[t]);
            }
          }
        }
      }
      __syncthreads();
    }
    if (row < N) {
      #pragma unroll
      for (int t = 0; t < MAXM; ++t) {
        if (t < M) {
          float a = acc[t];
          #pragma unroll
          for (int off = 32; off > 0; off >>= 1) a += __shfl_xor(a, off, 64);
          if (lane == 0) out[(size_t)t * ld_out + row] = bf16(a);
        }
      }
    }
  }
}

struct Params {
  const bf16* x; const bf16* w_qkvz; const bf16* w_ba;
  const bf16* w_conv; const bf16* b_conv;
  const float* A_log; const float* dt_bias;
  void* conv_state; void* ssm_state;
  void* conv_cand; void* ssm_cand;   // optional [M][stride] candidate snapshots for deferred MTP commit
  const bf16* norm_w; const bf16* w_out;
  bf16* qkvz; bf16* ba; bf16* conv_out; bf16* core_out; bf16* norm_out; bf16* out_partial;
  int* sync_cnt; int* sync_rel;
  int slot; int ssm_stride; int conv_stride;
  float eps; float scale;
  int epoch_base; int state_bf16;
  int M; int accepted;
};

template <class TCS>
__device__ __forceinline__ void body(const Params& p, int cta, int tid, TCS* cs, TCS* ss) {
  const int M = p.M, acc = p.accepted;
  __shared__ bf16 s_x[MAXM * 512];  // 4KB chunk cache (MAXM*512 bf16)
  gemv_m_chunk(p.x, p.w_qkvz, p.qkvz, QKVZ_N, HIDDEN, M, cta, tid, QKVZ_N, s_x);
  gemv_m_chunk(p.x, p.w_ba, p.ba, BA_N, HIDDEN, M, cta, tid, BA_N, s_x);
  q4rt::grid_barrier_auto(p.sync_cnt, p.sync_rel, cta, NCTA);

  // S2 conv1d(W=4)+SiLU：每线程负责 1 个通道，顺序处理 M 个 token，只把 accepted-1 时刻的 ring 写回
  const int g = cta * NTHR + tid;
  if (g < QKV_N) {
    const int c = g;
    const float w0 = float(p.w_conv[(size_t)c * 4 + 0]), w1 = float(p.w_conv[(size_t)c * 4 + 1]);
    const float w2 = float(p.w_conv[(size_t)c * 4 + 2]), w3 = float(p.w_conv[(size_t)c * 4 + 3]);
    const float bv = float(p.b_conv[c]);
    float h0 = float(cs[(size_t)c * 3 + 0]), h1 = float(cs[(size_t)c * 3 + 1]), h2 = float(cs[(size_t)c * 3 + 2]);
    float s0 = 0.f, s1 = 0.f, s2 = 0.f;
    TCS* cc = p.conv_cand ? reinterpret_cast<TCS*>(p.conv_cand) : nullptr;
    for (int t = 0; t < M; ++t) {
      const float xin = float(p.qkvz[(size_t)t * QKVZ_N + c]);
      const float xv = h0 * w0 + h1 * w1 + h2 * w2 + xin * w3 + bv;
      h0 = h1; h1 = h2; h2 = xin;
      p.conv_out[(size_t)t * QKV_N + c] = bf16(silu_f(xv));
      if (cc) {
        TCS* dst = cc + (size_t)t * p.conv_stride + (size_t)c * 3;
        dst[0] = TCS(h0); dst[1] = TCS(h1); dst[2] = TCS(h2);
      } else if (t == acc - 1) { s0 = h0; s1 = h1; s2 = h2; }
    }
    if (!cc) {
      cs[(size_t)c * 3 + 0] = TCS(s0);
      cs[(size_t)c * 3 + 1] = TCS(s1);
      cs[(size_t)c * 3 + 2] = TCS(s2);
    }
  }
  q4rt::grid_barrier_auto(p.sync_cnt, p.sync_rel, cta, NCTA);

  // S3 GDN scan：16 heads x 4 V-splits = 64 CTA；lq/lk 按 token 预计算进共享内存
  __shared__ float lq[MAXM][HD], lk[MAXM][HD], redq[2], redk[2];
  if (cta < HV * 4) {
    const int h = cta >> 2, vs = cta & 3, kh = h >> 1;
    for (int t = 0; t < M; ++t) {
      if (tid < HD) {
        const bf16* co = p.conv_out + (size_t)t * QKV_N;
        float qv = float(co[kh * HD + tid]), kv = float(co[KEY_DIM + kh * HD + tid]);
        float sq = qv * qv, sk = kv * kv;
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) { sq += __shfl_xor(sq, off, 64); sk += __shfl_xor(sk, off, 64); }
        if ((tid & 63) == 0) { redq[tid >> 6] = sq; redk[tid >> 6] = sk; }
      }
      __syncthreads();
      if (tid < HD) {
        const bf16* co = p.conv_out + (size_t)t * QKV_N;
        float qv = float(co[kh * HD + tid]), kv = float(co[KEY_DIM + kh * HD + tid]);
        lq[t][tid] = qv * p.scale / sqrtf(redq[0] + redq[1] + 1e-6f);
        lk[t][tid] = kv / sqrtf(redk[0] + redk[1] + 1e-6f);
      }
      __syncthreads();
    }
    const int rl = tid >> 4, sub = tid & 15, k0 = sub * 8, row = vs * 32 + rl;
    TCS* srow = ss + ((size_t)h * HD + row) * HD + k0;
    float hs[8], hsave[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) hs[i] = float(srow[i]);
    const float gA = -__expf(p.A_log[h]);
    for (int t = 0; t < M; ++t) {
      const float xa = float(p.ba[(size_t)t * BA_N + HV + h]) + p.dt_bias[h];
      const float decay = __expf(gA * softplus_f(xa));
      const float beta = 1.f / (1.f + __expf(-float(p.ba[(size_t)t * BA_N + h])));
      #pragma unroll
      for (int i = 0; i < 8; ++i) hs[i] *= decay;
      float kvdot = 0.f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) kvdot = fmaf(hs[i], lk[t][k0 + i], kvdot);
      #pragma unroll
      for (int off = 1; off <= 8; off <<= 1) kvdot += __shfl_xor(kvdot, off, 64);
      const float vv = float(p.conv_out[(size_t)t * QKV_N + 2 * KEY_DIM + h * HD + row]);
      const float dd = (vv - kvdot) * beta;
      float o = 0.f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) { hs[i] = fmaf(dd, lk[t][k0 + i], hs[i]); o = fmaf(hs[i], lq[t][k0 + i], o); }
      #pragma unroll
      for (int off = 1; off <= 8; off <<= 1) o += __shfl_xor(o, off, 64);
      if (sub == 0) p.core_out[(size_t)t * VAL_DIM + h * HD + row] = bf16(o);
      TCS* sc = p.ssm_cand ? reinterpret_cast<TCS*>(p.ssm_cand) : nullptr;
      if (sc) {
        TCS* sdst = sc + (size_t)t * p.ssm_stride + ((size_t)h * HD + row) * HD + k0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sdst[i] = TCS(hs[i]);
      } else if (t == acc - 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) hsave[i] = hs[i];
      }
    }
    if (!p.ssm_cand) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) srow[i] = TCS(hsave[i]);
    }
  }
  q4rt::grid_barrier_auto(p.sync_cnt, p.sync_rel, cta, NCTA);

  // S4 RMSNormGated：M*16 个 (t,h) 任务，每 CTA 一个
  if (cta < M * HV) {
    const int t = cta / HV, h = cta % HV;
    __shared__ float redn[2];
    if (tid < HD) {
      float xv = float(p.core_out[(size_t)t * VAL_DIM + h * HD + tid]);
      float sq = xv * xv;
      #pragma unroll
      for (int off = 32; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 64);
      if ((tid & 63) == 0) redn[tid >> 6] = sq;
    }
    __syncthreads();
    if (tid < HD) {
      float xv = float(p.core_out[(size_t)t * VAL_DIM + h * HD + tid]);
      float zv = float(p.qkvz[(size_t)t * QKVZ_N + QKV_N + h * HD + tid]);
      float rstd = rsqrtf((redn[0] + redn[1]) / HD + p.eps);
      p.norm_out[(size_t)t * VAL_DIM + h * HD + tid] = bf16(xv * rstd * float(p.norm_w[tid]) * silu_f(zv));
    }
  }
  q4rt::grid_barrier_auto(p.sync_cnt, p.sync_rel, cta, NCTA);

  // S5 out_proj 局部和（N=2048, K=2048 local）
  gemv_m_chunk(p.norm_out, p.w_out, p.out_partial, HIDDEN, VAL_DIM, M, cta, tid, HIDDEN, s_x);
}

__device__ __forceinline__ void gdn_seg1m_body(Params p) {
  const int cta = blockIdx.x, tid = threadIdx.x;
  if (p.state_bf16) {
    bf16* cs = reinterpret_cast<bf16*>(p.conv_state) + (size_t)p.slot * p.conv_stride;
    bf16* ss = reinterpret_cast<bf16*>(p.ssm_state) + (size_t)p.slot * p.ssm_stride;
    body<bf16>(p, cta, tid, cs, ss);
  } else {
    float* cs = reinterpret_cast<float*>(p.conv_state) + (size_t)p.slot * p.conv_stride;
    float* ss = reinterpret_cast<float*>(p.ssm_state) + (size_t)p.slot * p.ssm_stride;
    body<float>(p, cta, tid, cs, ss);
  }
}
template <typename T>
__global__ __launch_bounds__(NTHR, 1) void gdn_commit_kernel(const T* cc, const T* sc, T* live_c, T* live_s,
                                                               int nc, int ns, int sel) {
  const int g = blockIdx.x * NTHR + threadIdx.x;
  const int stride = NCTA * NTHR;
  for (int i = g; i < nc; i += stride) live_c[i] = cc[(size_t)sel * nc + i];
  for (int i = g; i < ns; i += stride) live_s[i] = sc[(size_t)sel * ns + i];
}
}  // namespace q4mono