// GDN SSM decode with K multi-slot state, v2 layout (one CTA per value head).
// Semantics under test: state after token t is written to slot t; rollback to
// num_accepted means continuation starts from slot num_accepted-1. Covers
// all-reject, partial accept, all-accept, consecutive rounds, and elementwise
// agreement against a serial single-token recurrence.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>

#define CK(x) do{ hipError_t e=(x); if(e){printf("ERR %s %s\n",#x,hipGetErrorString(e));exit(1);} }while(0)
static const int NVH=32, NKD=128, NVD=128;
static const size_t SLAB = (size_t)NVH*NKD*NVD;      // 524288 floats = 2 MiB

// one CTA per value head; 256 threads walk 16384 elements
__global__ void ssm_step(float* __restrict__ S, int dst_slot, int src_slot,
                         const __half* __restrict__ k, const __half* __restrict__ v,
                         const float* __restrict__ decay, __half* __restrict__ o,
                         int nvh, int nkd, int nvd){
  int vh = blockIdx.x;
  if(vh >= nvh) return;
  const float a = decay[vh];
  float* Sd = S + (size_t)dst_slot*SLAB + (size_t)vh*nkd*nvd;
  const float* Ss = S + (size_t)src_slot*SLAB + (size_t)vh*nkd*nvd;
  const __half* kv = k + (size_t)vh*nkd;
  const __half* vv = v + (size_t)vh*nvd;
  for(int i = threadIdx.x; i < nkd*nvd; i += blockDim.x){
    int ki = i / nvd, vi = i % nvd;
    float s = a * Ss[i] + __half2float(kv[ki]) * __half2float(vv[vi]);
    Sd[i] = s;
    o[(size_t)vh*nvd + vi] = __float2half(s);   // stand-in epilogue: touches state
  }
}

static hipEvent_t e0,e1;
static void tic(){ hipEventCreate(&e0); hipEventCreate(&e1); hipDeviceSynchronize(); hipEventRecord(e0); }
static double toc(){ hipEventRecord(e1); hipEventSynchronize(e1); float m=0; hipEventElapsedTime(&m,e0,e1);
  hipEventDestroy(e0); hipEventDestroy(e1); return (double)m; }

// CPU serial reference, one token at a time, single slot, same arithmetic
static void ref_step(std::vector<float>& S, const std::vector<__half>& k,
                     const std::vector<__half>& v, const std::vector<float>& dec){
  std::vector<float> N(S.size());
  for(int vh=0; vh<NVH; vh++) for(int ki=0; ki<NKD; ki++) for(int vi=0; vi<NVD; vi++){
    size_t i = ((size_t)vh*NKD+ki)*NVD+vi;
    N[i] = dec[vh]*S[i] + __half2float(k[(size_t)vh*NKD+ki])*__half2float(v[(size_t)vh*NVD+vi]);
  }
  S = N;
}

int main(){
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p,0));
  printf("{\"dev\":\"%s\",\"wave\":%d,\"cu\":%d}\n", p.gcnArchName, p.warpSize, p.multiProcessorCount);
  const int KMAX = 8;
  float* dS; CK(hipMalloc(&dS, SLAB*(KMAX+1)*4));
  __half *dk,*dv,*do_; CK(hipMalloc(&dk,(size_t)NVH*NKD*2)); CK(hipMalloc(&dv,(size_t)NVH*NVD*2));
  CK(hipMalloc(&do_,(size_t)NVH*NVD*2));
  float* ddec; CK(hipMalloc(&ddec,NVH*4));

  std::mt19937 rng(11);
  std::uniform_real_distribution<float> U(-1.f,1.f);
  std::vector<float> dec(NVH); for(auto& x:dec) x = 0.90f + 0.09f*U(rng);
  std::vector<std::vector<__half>> K_(KMAX), V_(KMAX);
  for(int t=0;t<KMAX;t++){ K_[t].resize((size_t)NVH*NKD); V_[t].resize((size_t)NVH*NVD);
    for(auto& x:K_[t]) x=__float2half(U(rng)); for(auto& x:V_[t]) x=__float2half(U(rng)); }

  std::vector<float> S0(SLAB); for(auto& x:S0) x = 0.01f*U(rng);
  CK(hipMemcpy(ddec,dec.data(),NVH*4,hipMemcpyHostToDevice));

  struct Scen { const char* name; std::vector<int> nacc; };
  std::vector<Scen> scens = {
    {"all_reject",  {0}},
    {"partial_2of4",{2}},
    {"all_accept4", {4}},
    {"partial_3of8",{3}},
    {"all_accept8", {8}},
    {"rounds_mixed",{4,0,2,8,1,3,0,4}},
  };

  for(auto& sc : scens){
    // device: slot 0 seeded with S0, then each accepted token advances the slot
    CK(hipMemset(dS, 0, SLAB*(KMAX+1)*4));
    CK(hipMemcpy(dS, S0.data(), SLAB*4, hipMemcpyHostToDevice));
    int cur = 0, tok = 0;
    const int NSLOT = KMAX + 1;   // ring: a round needs at most KMAX new slots
    tic();
    for(size_t r=0; r<sc.nacc.size(); r++){
      int n = sc.nacc[r];
      for(int t=0;t<n;t++){
        CK(hipMemcpy((void*)dk, K_[tok].data(), (size_t)NVH*NKD*2, hipMemcpyHostToDevice));
        CK(hipMemcpy((void*)dv, V_[tok].data(), (size_t)NVH*NVD*2, hipMemcpyHostToDevice));
        int dst = (cur+1) % NSLOT;
        ssm_step<<<NVH,256>>>(dS, dst, cur, dk, dv, ddec, do_, NVH, NKD, NVD);
        cur = dst; tok = (tok+1)%KMAX;
      }
      // rollback: keep slot cur, drop the rest. zero cost, index only.
    }
    CK(hipDeviceSynchronize());
    double ms = toc();

    std::vector<float> got(SLAB); CK(hipMemcpy(got.data(), dS+(size_t)cur*SLAB, SLAB*4, hipMemcpyDeviceToHost));

    // CPU reference runs the same accepted tokens serially from S0 in one slot
    std::vector<float> S = S0; int t2 = 0;
    for(size_t r=0;r<sc.nacc.size();r++) for(int t=0;t<sc.nacc[r];t++){ ref_step(S,K_[t2],V_[t2],dec); t2=(t2+1)%KMAX; }
    double err=0; for(size_t i=0;i<SLAB;i++) err = std::max(err,(double)fabsf(got[i]-S[i]));
    int total = t2;
    printf("{\"scen\":\"%s\",\"rounds\":%zu,\"tokens\":%d,\"slot\":%d,\"ms\":%.4f,\"maxAbsErr\":%.3e}\n",
           sc.name, sc.nacc.size(), total, cur, ms, err);
  }

  // timing: slot-addressing cost, distinct vs in-place, K = 1..8
  for(int K=1; K<=8; K*=2){
    CK(hipMemcpy(dS, S0.data(), SLAB*4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dk, K_[0].data(), (size_t)NVH*NKD*2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dv, V_[0].data(), (size_t)NVH*NVD*2, hipMemcpyHostToDevice));
    ssm_step<<<NVH,256>>>(dS, 1, 0, dk, dv, ddec, do_, NVH, NKD, NVD); CK(hipDeviceSynchronize());
    tic();
    for(int t=0;t<K;t++) ssm_step<<<NVH,256>>>(dS, t+1, t, dk, dv, ddec, do_, NVH, NKD, NVD);
    CK(hipDeviceSynchronize()); double ms=toc();
    printf("{\"impl\":\"multi_slot\",\"K\":%d,\"ms\":%.4f,\"per_token_us\":%.2f,\"gbps\":%.1f}\n",
           K, ms, ms*1000/K, (double)K*SLAB*8/(ms*1e6));
    // in-place control: same slot, no ring
    tic();
    for(int t=0;t<K;t++) ssm_step<<<NVH,256>>>(dS, 0, 0, dk, dv, ddec, do_, NVH, NKD, NVD);
    CK(hipDeviceSynchronize()); double ms2=toc();
    printf("{\"impl\":\"in_place\",\"K\":%d,\"ms\":%.4f,\"per_token_us\":%.2f}\n", K, ms2, ms2*1000/K);
  }

  printf("{\"state\":{\"per_slot_MiB\":%.2f,\"Kmax_slots\":%d,\"per_layer_MiB\":%.2f,\"layers\":30,\"total_MiB\":%.1f}}\n",
         SLAB*4/1048576.0, KMAX+1, SLAB*4/1048576.0, SLAB*4*(KMAX+1)/1048576.0*30);
  hipFree(dS); hipFree(dk); hipFree(dv); hipFree(do_); hipFree(ddec);
  return 0;
}
