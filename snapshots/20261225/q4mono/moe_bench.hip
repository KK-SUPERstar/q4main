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
// 复用 q4_fused_b.hip q4_fb_router_topk 的 warp-per-row 逻辑：softmax(exp(v-max)/(sum+1e-8)) + 迭代 argmax topk + renorm
__device__ __forceinline__ void router_topk_warp(const float* __restrict__ logits, int row, float* __restrict__ out_w,
                                                 int* __restrict__ out_ids, int lane, int E, int k) {
  constexpr int EPL = 8;
  float p[8]; const int base = lane * EPL;
  if (base + EPL <= E) {
    const float4 a = reinterpret_cast<const float4*>(logits + (size_t)row * E + base)[0];
    const float4 b = reinterpret_cast<const float4*>(logits + (size_t)row * E + base)[1];
    p[0]=a.x; p[1]=a.y; p[2]=a.z; p[3]=a.w; p[4]=b.x; p[5]=b.y; p[6]=b.z; p[7]=b.w;
  } else {
#pragma unroll
    for (int j = 0; j < EPL; ++j) p[j] = (base + j < E) ? logits[(size_t)row * E + base + j] : 0.f;
  }
  float m = -INFINITY;
#pragma unroll
  for (int j = 0; j < 8; ++j) m = fmaxf(m, p[j]);
#pragma unroll
  for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor(m, d, 32));
  float s = 0.f, pr[8], probs[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) { pr[j] = (base + j < E) ? expf(p[j] - m) : 0.f; s += pr[j]; }
#pragma unroll
  for (int d = 16; d; d >>= 1) s += __shfl_xor(s, d, 32);
  const float inv = 1.f / (s + 1e-8f);
#pragma unroll
  for (int j = 0; j < 8; ++j) probs[j] = (base + j < E) ? pr[j] * inv : -INFINITY;
  float sel = 0.f, wv[8]; int wi[8];
  for (int ki = 0; ki < k; ++ki) {
    MaxIdx loc = {-INFINITY, 0x7fffffff};
#pragma unroll
    for (int j = 0; j < 8; ++j) { MaxIdx c = {probs[j], base + j}; if (base + j >= E) c.i = 0x7fffffff; loc = better(loc, c); }
    MaxIdx g = warp_best(loc, lane);
    g.v = __shfl(g.v, 0, 32); g.i = __shfl(g.i, 0, 32);
    if (lane == 0) { wv[ki] = g.v; wi[ki] = g.i; }
    sel += g.v;
#pragma unroll
    for (int j = 0; j < 8; ++j) if (base + j == g.i) probs[j] = -INFINITY;
  }
  if (lane == 0) {
    const float norm = sel + 1e-8f;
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
template<int MODE>
__device__ __forceinline__ void moe_seg2_body(Params p){
  const int cta=blockIdx.x, tid=threadIdx.x;
  const int w=tid>>5, lane=tid&31;
  const int gwarp=cta*WARPS_PER_CTA+w; const int nwarps=NCTA*WARPS_PER_CTA;
  const int M=p.M;
  // S0 router logits: warp per (m, expert row); 256*M tasks
  const int nvec=HIDDEN>>3;
  const int router_tasks=M*N_EXPERTS;
  if(!(MODE&1)) for(int task=gwarp; task<router_tasks+M; task+=nwarps){
    if(task<router_tasks){
      const int m=task/N_EXPERTS, e=task-m*N_EXPERTS;
      const uint4* wr=reinterpret_cast<const uint4*>(p.w_router)+(size_t)e*nvec;
      const uint4* xr=reinterpret_cast<const uint4*>(p.x)+(size_t)m*nvec;
      float a=dot_bf16(wr,xr,nvec,lane);
      if(lane==0) p.logits[m*N_EXPERTS+e]=a;
    } else {
      const int m=task-router_tasks;
      if(m<M){
        const uint4* wr=reinterpret_cast<const uint4*>(p.wgate_s);
        const uint4* xr=reinterpret_cast<const uint4*>(p.x)+(size_t)m*nvec;
        float a=dot_bf16(wr,xr,nvec,lane);
        if(lane==0) p.sg[m]=1.f/(1.f+__expf(-a));
      }
    }
  }
  q4rt::grid_barrier_auto(p.sync_cnt,p.sync_rel,cta,NCTA);
  // S0b topk softmax：复用 q4fb RouterTopK warp-per-row（renorm），CTA0 的前 M 个 warp 各处理一行
  if(!(MODE&2) && cta==0 && w<M){ router_topk_warp(p.logits,w,p.wt,p.eid,lane,N_EXPERTS,TOPK); }
  q4rt::grid_barrier_auto(p.sync_cnt,p.sync_rel,cta,NCTA);
  // S1 routed up/gate: warp per (s,n), s=m*8+j, n=0..511
  const int S=M*TOPK; const int routed_tasks=S*GU_N;
  if(!(MODE&4)) for(int task=gwarp; task<routed_tasks+M*GU_N; task+=nwarps){
    if(task<routed_tasks){
      const int s=task/GU_N, n=task-s*GU_N;
      const uint32_t e=(uint32_t)p.eid[s]; const int m=s/TOPK;
      if(e<(uint32_t)N_EXPERTS){
        const uint4* wr=reinterpret_cast<const uint4*>(p.w13)+((size_t)e*GU_N+n)*nvec;
        const uint4* xr=reinterpret_cast<const uint4*>(p.x)+(size_t)m*nvec;
        const int ntask=task+nwarps;
        if(ntask<routed_tasks){
          const int ns=ntask/GU_N, nn=ntask-ns*GU_N;
          const uint32_t ne=(uint32_t)p.eid[ns];
          if(ne<(uint32_t)N_EXPERTS)
            q4rt::prefetch_l2(p.w13+(((size_t)ne*GU_N+nn)*HIDDEN+lane*64),128);
        }
        float a=dot_bf16(wr,xr,nvec,lane);
        if(lane==0) p.H[(size_t)s*GU_N+n]=from_f(a);
      }
    } else {
      const int st=task-routed_tasks;
      const int m=st/GU_N, n=st-m*GU_N;
      const uint4* wr=reinterpret_cast<const uint4*>(p.w13_s)+(size_t)n*nvec;
      const uint4* xr=reinterpret_cast<const uint4*>(p.x)+(size_t)m*nvec;
      float a=dot_bf16(wr,xr,nvec,lane);
      if(lane==0) p.Hs[(size_t)m*GU_N+n]=from_f(a);
    }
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
  // S2 down combine: warp per (m,n_out); K2=256；复用 gu（bf16 中间）

  const int nvec2=INTER>>3; // 32
  if(!(MODE&16)) for(int task=gwarp; task<M*HIDDEN; task+=nwarps){
    const int m=task/HIDDEN, n=task-m*HIDDEN;
    if(lane==0){
      while(*(volatile int*)(p.mb_tag+36+m)<mb_round){ __builtin_amdgcn_s_sleep(32); }
      while(*(volatile int*)(p.mb_tag+40+m)<mb_round){ __builtin_amdgcn_s_sleep(32); }
    }
    __builtin_amdgcn_wave_barrier();
    float a0=0.f,a1=0.f;
    for(int j=0;j<TOPK;++j){
      const int s=m*TOPK+j; const uint32_t e=(uint32_t)p.eid[s];
      if(e>=(uint32_t)N_EXPERTS) continue;
      const float wj=p.wt[s];
      const uint4* wr=reinterpret_cast<const uint4*>(p.w2)+((size_t)e*HIDDEN+n)*nvec2;
      const uint4* gr=reinterpret_cast<const uint4*>(p.gu+(size_t)s*INTER);
      for(int i=lane;i<nvec2;i+=32){
        uint4 wv=wr[i], gv=gr[i];
        const uint16_t* wp=reinterpret_cast<const uint16_t*>(&wv);
        const uint16_t* gp=reinterpret_cast<const uint16_t*>(&gv);
        #pragma unroll
        for(int q=0;q<8;++q){
          float val=to_f(gp[q]); if(q&1) a1=fmaf(val*wj,to_f(wp[q]),a1); else a0=fmaf(val*wj,to_f(wp[q]),a0);
        }
      }
    }
    float b0=0.f,b1=0.f;
    const uint4* wrs=reinterpret_cast<const uint4*>(p.w2_s)+(size_t)n*nvec2;
    const uint4* grs=reinterpret_cast<const uint4*>(p.gu_s+(size_t)m*INTER);
    for(int i=lane;i<nvec2;i+=32){
      uint4 wv=wrs[i], gv=grs[i];
      const uint16_t* wp=reinterpret_cast<const uint16_t*>(&wv);
      const uint16_t* gp=reinterpret_cast<const uint16_t*>(&gv);
      #pragma unroll
      for(int q=0;q<8;++q){
        float val=to_f(gp[q]); if(q&1) b1=fmaf(val,to_f(wp[q]),b1); else b0=fmaf(val,to_f(wp[q]),b0);
      }
    }
    float sh=b0+b1;
    #pragma unroll
    for(int d=16;d;d>>=1) sh+=__shfl_down(sh,d,32);
    float a=a0+a1;
    #pragma unroll
    for(int d=16;d;d>>=1) a+=__shfl_down(a,d,32);
    if(lane==0) p.out_partial[(size_t)m*HIDDEN+n]=from_f(a+sh*p.sg[m]);
  }
}
} // namespace q4ms2
#define MKMOE(MODE) __global__ __launch_bounds__(q4ms2::NTHR,3) void bench_moe_##MODE(q4ms2::Params p){ q4ms2::moe_seg2_body<MODE>(p); } extern "C" int run_moemode##MODE(const void* ps, void* st){ bench_moe_##MODE<<<q4ms2::NCTA,q4ms2::NTHR,0,(hipStream_t)st>>>(*reinterpret_cast<const q4ms2::Params*>(ps)); return (int)hipGetLastError(); }
MKMOE(0)
MKMOE(1)
MKMOE(2)
MKMOE(4)
MKMOE(16)
MKMOE(23)
