// moe_seg2.hip — Qwen4 gfx936 Monokernel 第二持久化段（post-attention，pre-RCCL）
// 复用 q4_moe_b.hip 的计算语义（warp-per-row uint4 bf16, SwiGLU bf16 中间, 加权求和 fp32,
// 无原子确定性归约）。80 CTA x 512 threads = 1280 warps；arrival-counter barrier 段内同步。
// 覆盖：Router GEMV(256x2048)+top8 softmax -> routed MoE up/gate (8 slots x 512)
//       -> SwiGLU + down_proj 局部和 weighted combine -> out_partial[M,2048]。
// 边界：out_partial 之后由 vLLM/RCCL allreduce；HC mlp mix 与 shared expert 暂未并入本段（下一步）。
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>
#include <math.h>
#include "mono_runtime.cuh"
#include <du_mma.h>
namespace q4ms2 {

constexpr int NCTA=240, NTHR=512, WARPS_PER_CTA=16; // 32-wide warps for uint4 GEMV
constexpr int MAXM=4, HIDDEN=2048, N_EXPERTS=256, TOPK=8, INTER=256, GU_N=512;
__device__ __forceinline__ float to_f(uint16_t b){return __uint_as_float((uint32_t)b<<16);}
__device__ __forceinline__ uint16_t from_f(float f){
  uint32_t u=__float_as_uint(f);
  if((u&0x7F800000u)==0x7F800000u){uint32_t hi=((u>>16)&0x7FFFu)|((u>>31)<<15);
    if((u&0x7FFFFFu)!=0u&&(hi&0x7Fu)==0u)hi|=1u;return (uint16_t)hi;}
  return (uint16_t)((u+0x7FFFu+((u>>16)&1u))>>16);
}
struct MaxIdx { float v; int i; };
__device__ __forceinline__ MaxIdx better(MaxIdx a, MaxIdx b) {
  if (b.v > a.v) return b;
  if (b.v == a.v && b.i < a.i) return b;
  return a;
}
__device__ __forceinline__ MaxIdx warp_best(MaxIdx m, int lane) {
#pragma unroll
  for (int d = 16; d; d >>= 1) { MaxIdx o = {__shfl_down(m.v, d, 32), __shfl_down(m.i, d, 32)}; m = better(m, o); }
  return m;
}
// Exact FlagGems topk_softmax semantics on gfx936:
// 64-lane wave, 4 contiguous experts per lane, FP32 softmax with exp2(v*log2e),
// row_shr:8/4/2/1 pairwise tree + row_bcast:15/31, iterative argmax top8, renorm.
__device__ __forceinline__ float dpp_sum64(float v, int lane) {
#pragma unroll
  for (int d = 8; d >= 1; d >>= 1) {
    const int sl = (lane >= d) ? (lane - d) : 0;
    const float sv = __shfl(v, sl, 64);       // all lanes must execute shfl
    v = (lane >= d) ? (sv + v) : v;
  }
  const int row = lane >> 4;
  // All lanes must execute shfl (wave-wide collective); select odd rows after.
  const int src = (row & 1) ? ((row - 1) * 16 + 15) : 15;
  float rbnb = __shfl(v, src, 64);
  if (row & 1) v = rbnb + v;
  float nb = __shfl(v, 31, 64);
  v = nb + v;
  return v;
}
__device__ __forceinline__ void router_topk_wave64(const float* __restrict__ logits, int row, float* __restrict__ out_w,
                                                   int* __restrict__ out_ids, int lane, int E, int k) {
  constexpr int EPL = 4;
  const int base = lane * EPL;
  float p[EPL];
#pragma unroll
  for (int j = 0; j < EPL; ++j)
    p[j] = (base + j < E) ? logits[(size_t)row * E + base + j] : -INFINITY;
  float m = fmaxf(fmaxf(p[0], p[1]), p[2]); m = fmaxf(m, p[3]);
  float mm = m;
  mm = fmaxf(mm, __shfl_xor(mm, 1, 64));
  mm = fmaxf(mm, __shfl_xor(mm, 2, 64));
  mm = fmaxf(mm, __shfl_xor(mm, 4, 64));
  mm = fmaxf(mm, __shfl_xor(mm, 8, 64));
  mm = fmaxf(mm, __shfl_xor(mm, 16, 64));
  mm = fmaxf(mm, __shfl_xor(mm, 32, 64));
  float e[4], es = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    e[j] = (base + j < E) ? exp2f((p[j] - mm) * 1.4426950408889634f) : 0.f;
  }
  es = ((e[0] + e[1]) + e[2]) + e[3];
  float sum = dpp_sum64(es, lane);
  sum = __shfl(sum, 63, 64);
  const float denom = sum + 1e-8f;
  float probs[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) probs[j] = (base + j < E) ? (e[j] / denom) : -INFINITY;
  float sel = 0.f, wv[8]; int wi[8];
  for (int ki = 0; ki < k; ++ki) {
    MaxIdx loc = {-INFINITY, 0x7fffffff};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (base + j < E) { MaxIdx c = {probs[j], base + j}; loc = better(loc, c); }
    }
    MaxIdx g = loc;
#pragma unroll
    for (int d = 32; d; d >>= 1) {
      MaxIdx o = {__shfl_down(g.v, d, 64), __shfl_down(g.i, d, 64)};
      g = better(g, o);
    }
    g.v = __shfl(g.v, 0, 64); g.i = __shfl(g.i, 0, 64);
    if (lane == 0) { wv[ki] = g.v; wi[ki] = g.i; }
    sel += g.v;
#pragma unroll
    for (int j = 0; j < 4; ++j) if (base + j == g.i) probs[j] = -INFINITY;
  }
  const float norm = sel + 1e-8f;
  if (lane == 0) {
    for (int ki = 0; ki < k; ++ki) { out_w[row * k + ki] = wv[ki] / norm; out_ids[row * k + ki] = wi[ki]; }
  }
}

struct Params{
  const uint16_t* x;        // [M,2048]
  const uint16_t* w_router; // [256,2048]
  const uint16_t* w13;      // [256,512,2048] gate rows 0..255, up 256..511
  const uint16_t* w2;       // [256,2048,256]
  float* logits;            // [MAXM,256]
  int* eid;                 // [MAXM*TOPK]
  float* wt;                // [MAXM*TOPK]
  uint16_t* H;              // [MAXM*TOPK, 512]
  uint16_t* gu;             // [MAXM*TOPK, 256] bf16 SwiGLU 中间（一次算好，down 阶段复用）
  uint16_t* out_partial;    // [M,2048] bf16 (row-parallel 局部和)
  int* sync_cnt; int* sync_rel; int* mb_tag;
  int M; int epoch_base;
  const uint16_t* w13_s;    // shared expert local TP gate/up [512,2048]
  const uint16_t* w2_s;     // shared expert local TP down [2048,256]
  const uint16_t* wgate_s;  // shared expert gate [1,2048]
  uint16_t* Hs;             // [MAXM,512] shared gate/up
  uint16_t* gu_s;           // [MAXM,256] shared SwiGLU
  float* sg;                // [MAXM] sigmoid(shared gate)
  // Optional split shared-expert layout for zero-copy live vLLM alias.
  // Non-null w_s_gate/w_s_up override w13_s; w_s_down overrides w2_s.
  const uint16_t* w_s_gate; // [256,2048]
  const uint16_t* w_s_up;   // [256,2048]
  const uint16_t* w_s_down; // [2048,256]
};
__device__ __forceinline__ float dot_bf16(const uint4* w, const uint4* x, int nvec, int lane){
  float a0=0.f,a1=0.f;
  for(int i=lane;i<nvec;i+=32){
    uint4 wv=w[i], xv=x[i];
    const uint16_t* wp=reinterpret_cast<const uint16_t*>(&wv);
    const uint16_t* xp=reinterpret_cast<const uint16_t*>(&xv);
    #pragma unroll
    for(int j=0;j<8;j+=2){a0=fmaf(to_f(wp[j]),to_f(xp[j]),a0);a1=fmaf(to_f(wp[j+1]),to_f(xp[j+1]),a1);}
  }
  float a=a0+a1;
  #pragma unroll
  for(int d=16;d;d>>=1) a+=__shfl_down(a,d,32);
  return a;
}
// Exact production split-K CG GEMV order: z=0..RS-1 sequential, each z
// warp-lane strided uint4 loads, alternating acc0/acc1 fmaf, shfl_down tree,
// lane0 sums z partials from 0.f. Only lane0 result is valid.
template<int RS, int KPER>
__device__ __forceinline__ float dot_splitk_cg_row(const uint16_t* wrow, const uint16_t* xrow, int lane) {
  constexpr int VECP = KPER >> 3;
  float total = 0.f;
#pragma unroll
  for (int z = 0; z < RS; ++z) {
    const int k0 = z * KPER;
    float a0 = 0.f, a1 = 0.f;
    for (int i = lane; i < VECP; i += 32) {
      const int kk = k0 + (i << 3);
      uint4 wv = *reinterpret_cast<const uint4*>(wrow + kk);
      uint4 xv = *reinterpret_cast<const uint4*>(xrow + kk);
      const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
      const uint16_t* xp = reinterpret_cast<const uint16_t*>(&xv);
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        if (q & 1) a1 = fmaf(to_f(wp[q]), to_f(xp[q]), a1);
        else       a0 = fmaf(to_f(wp[q]), to_f(xp[q]), a0);
      }
    }
    float v = a0 + a1;
#pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_down(v, d, 32);
    if (lane == 0) total += v;
  }
  return total;
}

// Read one weight row once, accumulate M token dot products (weight reuse across M).
__device__ __forceinline__ void dot_w_reuse_m(const uint4* w, const uint4* x, int M, int nvec, int lane, float* outM){
  float a0[4]={0.f,0.f,0.f,0.f}, a1[4]={0.f,0.f,0.f,0.f};
  for(int i=lane;i<nvec;i+=32){
    uint4 wv=w[i];
    const uint16_t* wp=reinterpret_cast<const uint16_t*>(&wv);
    for(int m=0;m<M;++m){
      uint4 xv=x[(size_t)m*nvec+i];
      const uint16_t* xp=reinterpret_cast<const uint16_t*>(&xv);
      #pragma unroll
      for(int j=0;j<8;j+=2){a0[m]=fmaf(to_f(wp[j]),to_f(xp[j]),a0[m]);a1[m]=fmaf(to_f(wp[j+1]),to_f(xp[j+1]),a1[m]);}
    }
  }
  for(int m=0;m<M;++m){
    float a=a0[m]+a1[m];
    #pragma unroll
    for(int d=16;d;d>>=1) a+=__shfl_down(a,d,32);
    outM[m]=a;
  }
}
__device__ __forceinline__ void moe_seg2_body(Params p){
  const int cta=blockIdx.x, tid=threadIdx.x;
  const int w=tid>>5, lane=tid&31;
  const int gwarp=cta*WARPS_PER_CTA+w; const int nwarps=NCTA*WARPS_PER_CTA;
  const int M=p.M;
  // S0 router logits: warp per (m, expert row); 256*M tasks
  const int nvec=HIDDEN>>3;
  const int router_tasks=M*N_EXPERTS;
  const int spread=w*NCTA+cta;
  for(int task=spread; task<router_tasks+M; task+=nwarps){
    if(task<router_tasks){
      const int m=task/N_EXPERTS, e=task-m*N_EXPERTS;
      // Production router GEMV: splitK CG (split=8, kper=256), BF16 logits.
      float a=dot_splitk_cg_row<8,256>(p.w_router+(size_t)e*HIDDEN, p.x+(size_t)m*HIDDEN, lane);
      if(lane==0) p.logits[m*N_EXPERTS+e]=to_f(from_f(a));
    } else {
      const int m=task-router_tasks;
      if(m<M){
        const uint16_t* xrow=p.x+(size_t)m*HIDDEN;
        float a=dot_splitk_cg_row<8,256>(p.wgate_s,xrow,lane);
        if(lane==0){
          const uint16_t gb=from_f(a);
          const float g=to_f(gb);
          const float sig=1.f/(1.f+expf(-g));
          p.sg[m]=to_f(from_f(sig));
        }
      }
    }
  }
  q4rt::grid_barrier_auto(p.sync_cnt,p.sync_rel,cta,NCTA);
  // S0b topk softmax：复用 q4fb RouterTopK warp-per-row（renorm），CTA0 的前 M 个 warp 各处理一行
  if(cta==0 && (tid>>6)<M){ router_topk_wave64(p.logits,tid>>6,p.wt,p.eid,tid&63,N_EXPERTS,TOPK); }
  q4rt::grid_barrier_auto(p.sync_cnt,p.sync_rel,cta,NCTA);
  // S1 routed up/gate: FlagGems fused_moe_kernel `tl.dot` exact order via
  // du_mma (16x16x16 BF16->FP32, K streamed 16 at a time in natural order,
  // accumulator chained across all 128 K steps). One wave64 per (slot, 16-output tile).
  // Direct global->fragment loads in du_mma lane layout remove shared A/B
  // transpose, both LDS matrix loads, and both per-K wave barriers while
  // keeping identical mmac operands and K accumulation order.
  const int S=M*TOPK;
  __shared__ __align__(16) unsigned char mmac_sm[8][1024];
  {
    const int wave64 = tid >> 6;            // 0..7
    const int lane64 = tid & 63;
    const int slot = wave64;                // unique accumulator scratch per wave
    const int tiles_per = GU_N >> 4;        // 32
    const int routed_tiles = S * tiles_per;
    if (cta < routed_tiles) {
      const int task = cta + wave64 * NCTA;
      const bool active = (task < routed_tiles);
      int s = 0, n0 = 0, m = 0; uint32_t e = 0; bool valid = false;
      float* sC = reinterpret_cast<float*>(mmac_sm[slot]);
      du::dumma::DUFragment<du::dumma::accumulator, 16, 16, 16, float> acc;
      if (active) {
        s = task / tiles_per;
        const int nt = task - s * tiles_per;
        n0 = nt << 4;
        m = s / TOPK;
        const uint32_t e_raw = (uint32_t)p.eid[s];
        valid = (e_raw < (uint32_t)N_EXPERTS);
        e = valid ? e_raw : 0u;
        du::dumma::du_fill_fragment(acc, 0.0f);
      }
      const __hip_bfloat16* w = reinterpret_cast<const __hip_bfloat16*>(p.w13)
                              + ((size_t)e * GU_N + n0) * HIDDEN;
      const __hip_bfloat16* x = reinterpret_cast<const __hip_bfloat16*>(p.x)
                              + (size_t)m * HIDDEN;
      const int c = lane64 >> 2;              // load row inside 16-tile
      const int q = lane64 & 3;               // 16B contiguous chunk inside 64B pair
      const int drow = lane64 & 15;           // destination fragment row
      const int dkb = lane64 >> 4;            // destination fragment K block 0..3
      const int hi64 = dkb & 1;
      const int src0 = (drow << 2) | (dkb >> 1);        // K16 step 0 source lane
      const int src1 = (drow << 2) | (2 + (dkb >> 1));  // K16 step 1 source lane
      const bool arow = (drow == 0);          // only A row0 nonzero
      const int PF = 16;
      for (int k0 = 0; k0 < HIDDEN; k0 += 16 * PF) {
        uint4 wp[PF / 2]; uint64_t xbits[PF];
        if (active) {
          #pragma unroll
          for (int jp = 0; jp < PF / 2; ++jp) {
            wp[jp] = *reinterpret_cast<const uint4*>(w + (size_t)c * HIDDEN + k0 + jp * 32 + q * 8);
          }
          if (arow) {
            #pragma unroll
            for (int st = 0; st < PF; ++st) {
              xbits[st] = *reinterpret_cast<const uint64_t*>(x + k0 + st * 16 + ((lane64 >> 4) << 2));
            }
          }
          if (k0 + 16 * PF < HIDDEN) {
            q4rt::prefetch_l2(w + (size_t)c * HIDDEN + k0 + 16 * PF + q * 64, 128);
          }
        }
        #pragma unroll
        for (int jp = 0; jp < PF / 2; ++jp) {
          if (active) {
            const uint4 v = wp[jp];
            const uint32_t lox = __shfl(v.x, src0, 64), loy = __shfl(v.y, src0, 64);
            const uint32_t hix = __shfl(v.z, src0, 64), hiy = __shfl(v.w, src0, 64);
            const uint64_t w0 = hi64 ? ((uint64_t)hix | ((uint64_t)hiy << 32))
                                     : ((uint64_t)lox | ((uint64_t)loy << 32));
            const uint32_t lox1 = __shfl(v.x, src1, 64), loy1 = __shfl(v.y, src1, 64);
            const uint32_t hix1 = __shfl(v.z, src1, 64), hiy1 = __shfl(v.w, src1, 64);
            const uint64_t w1 = hi64 ? ((uint64_t)hix1 | ((uint64_t)hiy1 << 32))
                                     : ((uint64_t)lox1 | ((uint64_t)loy1 << 32));
            du::dumma::DUFragment<du::dumma::matrix_a, 16, 16, 16, __hip_bfloat16, du::dumma::row_major> fa0;
            du::dumma::DUFragment<du::dumma::matrix_b, 16, 16, 16, __hip_bfloat16, du::dumma::row_major> fb0;
            *reinterpret_cast<uint64_t*>(fa0.x) = arow ? xbits[jp * 2] : 0ull;
            *reinterpret_cast<uint64_t*>(fb0.x) = w0;
            du::dumma::du_mma_sync(acc, fa0, fb0, acc);
            du::dumma::DUFragment<du::dumma::matrix_a, 16, 16, 16, __hip_bfloat16, du::dumma::row_major> fa1;
            du::dumma::DUFragment<du::dumma::matrix_b, 16, 16, 16, __hip_bfloat16, du::dumma::row_major> fb1;
            *reinterpret_cast<uint64_t*>(fa1.x) = arow ? xbits[jp * 2 + 1] : 0ull;
            *reinterpret_cast<uint64_t*>(fb1.x) = w1;
            du::dumma::du_mma_sync(acc, fa1, fb1, acc);
          }
        }
      }
      if (active) du::dumma::du_store_matrix_sync(sC, acc, 16, du::dumma::mem_row_major);
      __builtin_amdgcn_wave_barrier();
      if (active && lane64 < 16) {
        p.H[(size_t)s * GU_N + n0 + lane64] = valid ? from_f(sC[lane64]) : (uint16_t)0;
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
  // S1 shared expert gate/up: production splitK CG GEMV on 32-lane logical warps.
  for (int st = gwarp; st < M * GU_N; st += nwarps) {
    const int m = st / GU_N, n = st - m * GU_N;
    const uint16_t* wrow;
    if (p.w_s_gate && p.w_s_up) {
      wrow = (n < INTER) ? (p.w_s_gate + (size_t)n * HIDDEN)
                         : (p.w_s_up + (size_t)(n - INTER) * HIDDEN);
    } else {
      wrow = p.w13_s + (size_t)n * HIDDEN;
    }
    const uint16_t* xrow = p.x + (size_t)m * HIDDEN;
    float a = dot_splitk_cg_row<4, 512>(wrow, xrow, lane);
    if (lane == 0) p.Hs[(size_t)m * GU_N + n] = from_f(a);
  }
  const int mb_round = q4rt::grid_barrier_auto(p.sync_cnt,p.sync_rel,cta,NCTA);
  // S1b CTA0..S-1 为 SwiGLU 生产者 CTA（每 CTA 负责一个 token-expert 槽位），
  // 写入 gu 后通过全局 tagged mailbox 发布；其余 CTA 进入 down 阶段等待所需槽位。
  if(cta<S){
    const int s=cta;
    if(tid<INTER){
      const float g=to_f(p.H[(size_t)s*GU_N+tid]), u=to_f(p.H[(size_t)s*GU_N+INTER+tid]);
      p.gu[(size_t)s*INTER+tid]=from_f((g/(1.f+__expf(-g)))*u);
    }
    __syncthreads();
    if(tid==0){
      __threadfence();
      const int m=s/TOPK;
      int d=atomicAdd(p.mb_tag+32+m,1);
      if((d&(TOPK-1))==TOPK-1){ __threadfence(); atomicExch(p.mb_tag+36+m,mb_round); }
    }
  } else if(cta>=S && cta<S+M){
    const int m=cta-S;
    if(tid<INTER){
      const float g=to_f(p.Hs[(size_t)m*GU_N+tid]), u=to_f(p.Hs[(size_t)m*GU_N+INTER+tid]);
      p.gu_s[(size_t)m*INTER+tid]=from_f((g/(1.f+__expf(-g)))*u);
    }
    __syncthreads();
    if(tid==0){ __threadfence(); atomicExch(p.mb_tag+40+m,mb_round); }
  }
  // S2 down: production FlagGems fused_moe_kernel down computes each slot via
  // tl.dot BF16 mmac (16x16x16 mmac chain over K=INTER=256 in natural order),
  // then fp32*tw -> BF16 per slot, sequential fp32 slot sum -> BF16; shared
  // down uses production splitK CG GEMV, BF16 sigmoid(gate)*down -> BF16,
  // final BF16 add. Phase A writes shared term for all (m,n); Phase B computes
  // routed mmac per (token m, 16-column tile) and combines in production order.
  {
    const int nvec2 = INTER >> 3;
    // Phase A: shared down -> BF16 sigmoid(gate)*down into out_partial.
    for (int st = gwarp; st < M * HIDDEN; st += nwarps) {
      const int m = st / HIDDEN, n = st - m * HIDDEN;
      if (lane == 0) {
        while (*(volatile int*)(p.mb_tag + 40 + m) < mb_round) { __builtin_amdgcn_s_sleep(32); }
      }
      __builtin_amdgcn_wave_barrier();
      const uint16_t* w2sp = p.w_s_down ? p.w_s_down : p.w2_s;
      float sh = dot_splitk_cg_row<1, 256>(w2sp + (size_t)n * INTER, p.gu_s + (size_t)m * INTER, lane);
      if (lane == 0) {
        const uint16_t db = from_f(sh);
        p.out_partial[(size_t)m * HIDDEN + n] = from_f(to_f(db) * p.sg[m]);
      }
    }
    q4rt::grid_barrier_auto(p.sync_cnt, p.sync_rel, cta, NCTA);
    // Phase B (opt-l6): CTA-parallel routed down. The 8 wave64 lanes of a CTA
    // each compute one TOPK slot for the SAME (m,n0) output tile in parallel
    // (K=INTER=256, 16 du_mma K16 steps, identical fragment operands/order).
    // Each wave stores its 16x16 fp32 accumulator into its own shared slot;
    // one CTA barrier, then wave0 combines slots in j=0..TOPK-1 order with the
    // identical bf16 round per slot and fp32 rsum. HBM bytes and all arithmetic
    // are unchanged; serialized 8-slot critical path becomes parallel and
    // routed-down active warps rise from 768 to up to 1920 (2.5x).
    const int wave64 = tid >> 6, lane64 = tid & 63;
    const int tiles_per = HIDDEN >> 4;   // 128
    const int total = M * tiles_per;
    const int c = lane64 >> 2;
    const int r0 = (lane64 & 3) << 2;
    const int src_lane = ((lane64 & 15) << 2) | (lane64 >> 4);
    const bool arow = ((lane64 & 15) == 0);
    for (int task = cta; task < total; task += NCTA) {
      const int m = task / tiles_per;
      const int n0 = (task - m * tiles_per) << 4;
      const int s = m * TOPK + wave64;
      const uint32_t eraw = (uint32_t)p.eid[s];
      const bool doj = eraw < (uint32_t)N_EXPERTS;
      const uint32_t e = doj ? eraw : 0u;
      du::dumma::DUFragment<du::dumma::accumulator, 16, 16, 16, float> acc;
      if (doj) du::dumma::du_fill_fragment(acc, 0.0f);
      const __hip_bfloat16* w = reinterpret_cast<const __hip_bfloat16*>(p.w2)
                              + ((size_t)e * HIDDEN + n0) * INTER;
      const __hip_bfloat16* x = reinterpret_cast<const __hip_bfloat16*>(p.gu)
                              + (size_t)s * INTER;
      {
        const int q = lane64 & 3;
        const int drow = lane64 & 15;
        const int dkb = lane64 >> 4;
        const int hi64 = dkb & 1;
        const int src0 = (drow << 2) | (dkb >> 1);
        const int src1 = (drow << 2) | (2 + (dkb >> 1));
        const bool arow2 = (drow == 0);
        for (int k0 = 0; k0 < INTER; k0 += 16 * 8) {
          uint4 wp[4]; uint64_t xbits[8];
          if (doj) {
            #pragma unroll
            for (int jp = 0; jp < 4; ++jp) {
              wp[jp] = *reinterpret_cast<const uint4*>(w + (size_t)c * INTER + k0 + jp * 32 + q * 8);
            }
            if (arow2) {
              #pragma unroll
              for (int st = 0; st < 8; ++st) {
                xbits[st] = *reinterpret_cast<const uint64_t*>(x + k0 + st * 16 + ((lane64 >> 4) << 2));
              }
            }
          }
          #pragma unroll
          for (int jp = 0; jp < 4; ++jp) {
            if (doj) {
              const uint4 v = wp[jp];
              const uint32_t lox = __shfl(v.x, src0, 64), loy = __shfl(v.y, src0, 64);
              const uint32_t hix = __shfl(v.z, src0, 64), hiy = __shfl(v.w, src0, 64);
              const uint64_t w0 = hi64 ? ((uint64_t)hix | ((uint64_t)hiy << 32))
                                       : ((uint64_t)lox | ((uint64_t)loy << 32));
              const uint32_t lox1 = __shfl(v.x, src1, 64), loy1 = __shfl(v.y, src1, 64);
              const uint32_t hix1 = __shfl(v.z, src1, 64), hiy1 = __shfl(v.w, src1, 64);
              const uint64_t w1 = hi64 ? ((uint64_t)hix1 | ((uint64_t)hiy1 << 32))
                                       : ((uint64_t)lox1 | ((uint64_t)loy1 << 32));
              du::dumma::DUFragment<du::dumma::matrix_a, 16, 16, 16, __hip_bfloat16, du::dumma::row_major> fa0;
              du::dumma::DUFragment<du::dumma::matrix_b, 16, 16, 16, __hip_bfloat16, du::dumma::row_major> fb0;
              *reinterpret_cast<uint64_t*>(fa0.x) = arow2 ? xbits[jp * 2] : 0ull;
              *reinterpret_cast<uint64_t*>(fb0.x) = w0;
              du::dumma::du_mma_sync(acc, fa0, fb0, acc);
              du::dumma::DUFragment<du::dumma::matrix_a, 16, 16, 16, __hip_bfloat16, du::dumma::row_major> fa1;
              du::dumma::DUFragment<du::dumma::matrix_b, 16, 16, 16, __hip_bfloat16, du::dumma::row_major> fb1;
              *reinterpret_cast<uint64_t*>(fa1.x) = arow2 ? xbits[jp * 2 + 1] : 0ull;
              *reinterpret_cast<uint64_t*>(fb1.x) = w1;
              du::dumma::du_mma_sync(acc, fa1, fb1, acc);
            }
          }
        }
      }
      float* sC = reinterpret_cast<float*>(mmac_sm[wave64]);
      if (doj) du::dumma::du_store_matrix_sync(sC, acc, 16, du::dumma::mem_row_major);
      __syncthreads();
      if (wave64 == 0 && lane64 < 16) {
        float rsum = 0.f;
        for (int j = 0; j < TOPK; ++j) {
          const int sj = m * TOPK + j;
          if ((uint32_t)p.eid[sj] < (uint32_t)N_EXPERTS) {
            const float* sCj = reinterpret_cast<const float*>(mmac_sm[j]);
            const float wd = sCj[lane64] * p.wt[sj];
            rsum += to_f(from_f(wd));
          }
        }
        const size_t idx = (size_t)m * HIDDEN + n0 + lane64;
        const uint16_t rb = from_f(rsum);
        const uint16_t sb = p.out_partial[idx];
        p.out_partial[idx] = from_f(to_f(rb) + to_f(sb));
      }
      __syncthreads();
    }
  }
}
} // namespace
