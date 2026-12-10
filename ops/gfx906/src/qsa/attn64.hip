// QSA sparse attention, wavefront-size-agnostic (gfx906 = wave64).
// Prior failures: kernels assumed 32-lane warps while gfx906 wavefronts are
// 64 lanes, combined with `if (w >= total) return;` before a full-mask
// __shfl_sync -> half a wavefront retired, the shuffle then referenced
// lanes that had exited. This version never returns early and never passes
// a mask: every reduction is a full-wavefront __shfl_xor and inactive slots
// simply contribute zeros.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>

#define CK(x) do{ hipError_t e=(x); if(e){printf("ERR %s @%d\n",hipGetErrorString(e),__LINE__);exit(1);} }while(0)

static double median(std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; }

__device__ __forceinline__ int lane_id(){ return threadIdx.x & (warpSize - 1); }

// one wavefront per (token,head); each lane owns D/warpSize dims
__global__ void attn_ws(const __half* q, const __half* k, const __half* v, __half* o,
                        int total, int D, int TOPK, float scale) {
  const int WS = warpSize;
  const int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) / WS);
  const int lane = lane_id();
  const bool act = gw < total;
  const int PER = D / WS;
  const int w = act ? gw : 0;
  const int base = lane * PER;
  extern __shared__ float sh[];
  float* qv = sh;                       // [WS*PER]
  float mx = -1e30f, l = 0.f;
  float acc[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] = 0.f;
  #pragma unroll
  for (int j = 0; j < 8; ++j)
    if (j < PER) qv[lane*PER + j] = act ? __half2float(q[(size_t)w*D + base + j]) : 0.f;
  __syncthreads();
  const float* myq = qv + lane*PER;
  for (int i = 0; i < TOPK; ++i) {
    const __half* kk = k + (size_t)i*D + base;
    float p = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) if (j < PER) p += myq[j] * __half2float(kk[j]);
    #pragma unroll
    for (int off = WS/2; off > 0; off >>= 1) p += __shfl_xor(p, off);
    p *= scale;
    float m2 = fmaxf(mx, p);
    float corr = __expf(mx - m2), pw = __expf(p - m2);
    l = l*corr + pw;
    const __half* vv = v + (size_t)i*D + base;
    #pragma unroll
    for (int j = 0; j < 8; ++j) if (j < PER) acc[j] = acc[j]*corr + pw*__half2float(vv[j]);
    mx = m2;
  }
  float inv = 1.f/(l + 1e-20f);
  #pragma unroll
  for (int j = 0; j < 8; ++j)
    if (j < PER && act) o[(size_t)w*D + base + j] = __float2half(acc[j]*inv);
}

// split-K: gw -> (row, split); each split owns TOPK/NS keys
__global__ void attn_ws_split(const __half* q, const __half* k, const __half* v,
                              float* po, float* pm, float* pl,
                              int total, int D, int TOPK, int NS, float scale) {
  const int WS = warpSize;
  const int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) / WS);
  const int lane = lane_id();
  const bool act = gw < total * NS;
  const int row = act ? gw / NS : 0;
  const int s   = act ? gw % NS : 0;
  const int PER = D / WS;
  const int base = lane * PER;
  extern __shared__ float sh[];
  float* qv = sh;
  #pragma unroll
  for (int j = 0; j < 8; ++j)
    if (j < PER) qv[lane*PER+j] = act ? __half2float(q[(size_t)row*D + base + j]) : 0.f;
  __syncthreads();
  const float* myq = qv + lane*PER;
  const int per = (TOPK + NS - 1) / NS;
  const int i0 = s*per, i1 = min(TOPK, i0 + per);
  float mx = -1e30f, l = 0.f, acc[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] = 0.f;
  for (int i = i0; i < i1; ++i) {
    const __half* kk = k + (size_t)i*D + base;
    float p = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) if (j < PER) p += myq[j]*__half2float(kk[j]);
    #pragma unroll
    for (int off = WS/2; off > 0; off >>= 1) p += __shfl_xor(p, off);
    p *= scale;
    float m2 = fmaxf(mx, p);
    float corr = __expf(mx-m2), pw = __expf(p-m2);
    l = l*corr + pw;
    const __half* vv = v + (size_t)i*D + base;
    #pragma unroll
    for (int j = 0; j < 8; ++j) if (j < PER) acc[j] = acc[j]*corr + pw*__half2float(vv[j]);
    mx = m2;
  }
  if (act) {
    const size_t off = ((size_t)row*NS + s)*D + base;
    #pragma unroll
    for (int j = 0; j < 8; ++j) if (j < PER) { po[off+j]=acc[j]; pm[off+j]=mx; pl[off+j]=l; }
  }
}

__global__ void attn_ws_merge(const float* po, const float* pm, const float* pl,
                              __half* o, int total, int D, int NS) {
  const int WS = warpSize, lane = lane_id();
  const int gw = (int)((blockIdx.x*blockDim.x + threadIdx.x)/WS);
  const bool act = gw < total;
  const int row = act ? gw : 0;
  const int PER = D/WS, base = lane*PER;
  extern __shared__ float sh[];
  float* qv = sh;
  #pragma unroll
  for (int j = 0; j < 8; ++j)
    if (j < PER) qv[lane*PER+j] = act ? po[((size_t)row*NS+0)*D+base+j] : 0.f;
  float mx = act ? pm[((size_t)row*NS)*D+base] : -1e30f;
  for (int s = 1; s < NS; ++s) if (act) mx = fmaxf(mx, pm[((size_t)row*NS+s)*D+base]);
  __syncthreads();
  float acc[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] = 0.f;
  float l = 0.f;
  for (int s = 0; s < NS; ++s) {
    const size_t off = ((size_t)row*NS+s)*D + base;
    float ps = act ? pm[off] : -1e30f;
    float w = act ? __expf(ps - mx) : 0.f;
    l += act ? pl[off]*w : 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) if (j < PER) acc[j] += w * (act ? po[off+j] : 0.f);
  }
  float inv = 1.f/(l + 1e-20f);
  #pragma unroll
  for (int j = 0; j < 8; ++j)
    if (j < PER && act) o[(size_t)row*D + base + j] = __float2half(acc[j]*inv);
}

static float ref_dot(const std::vector<__half>& a, size_t ao, const std::vector<__half>& b, size_t bo, int D) {
  double s = 0;
  for (int i = 0; i < D; ++i) s += (double)__half2float(a[ao+i]) * __half2float(b[bo+i]);
  return (float)s;
}

int main(int argc, char** argv) {
  int dev = (argc > 1) ? atoi(argv[1]) : 0;
  int pressure = (argc > 2 && !strcmp(argv[2], "pressure"));
  const char* only = (argc > 3) ? argv[3] : "";
  CK(hipSetDevice(dev));
  hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, dev));
  printf("{\"op\":\"probe\",\"arch\":\"%s\",\"warpSize\":%d,\"cu\":%d}\n",
         prop.gcnArchName, prop.warpSize, prop.multiProcessorCount);
  const size_t PB = (size_t)512 << 20;
  float* dpress = nullptr;
  if (pressure) { CK(hipMalloc(&dpress, PB)); CK(hipMemset(dpress, 0, PB)); }

  const int HQ = 4, DD = 128;
  const int tops[] = {512, 2048};
  const int attnTs[] = {1, 32};
  for (int ti = 0; ti < 2; ++ti) for (int ki = 0; ki < 2; ++ki) {
    const int T = attnTs[ti], TOPK = tops[ki];
    if (only[0] && atoi(only) != T) continue;
    std::vector<__half> hq((size_t)T*HQ*DD), hkk((size_t)TOPK*DD), hvv((size_t)TOPK*DD);
    srand(31);
    for (auto& z : hq) z = __float2half((rand()%200-100)/400.0f);
    for (auto& z : hkk) z = __float2half((rand()%200-100)/400.0f);
    for (auto& z : hvv) z = __float2half((rand()%200-100)/400.0f);
    const float scale = 1.0f/sqrtf((float)DD);
    std::vector<float> refo((size_t)T*HQ*DD);
    for (int t = 0; t < T; ++t) for (int h = 0; h < HQ; ++h) {
      std::vector<double> sc(TOPK); double mx = -1e30;
      for (int i = 0; i < TOPK; ++i) {
        sc[i] = (double)ref_dot(hq, ((size_t)t*HQ+h)*DD, hkk, (size_t)i*DD, DD)*scale;
        mx = std::max(mx, sc[i]);
      }
      double l = 0; std::vector<double> acc(DD, 0.0);
      for (int i = 0; i < TOPK; ++i) {
        double w = exp(sc[i]-mx); l += w;
        for (int d = 0; d < DD; ++d) acc[d] += w*__half2float(hvv[(size_t)i*DD+d]);
      }
      for (int d = 0; d < DD; ++d) refo[((size_t)t*HQ+h)*DD+d] = (float)(acc[d]/l);
    }
    __half *dq,*dk,*dv,*dout; float *po,*pm,*pl;
    CK(hipMalloc(&dq, hq.size()*2)); CK(hipMalloc(&dk, hkk.size()*2)); CK(hipMalloc(&dv, hvv.size()*2));
    CK(hipMalloc(&dout, (size_t)T*HQ*DD*2));
    CK(hipMemcpy(dq, hq.data(), hq.size()*2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dk, hkk.data(), hkk.size()*2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dv, hvv.data(), hvv.size()*2, hipMemcpyHostToDevice));
    const int total = T*HQ, NS = 4;
    size_t psz = (size_t)total*NS*DD;
    CK(hipMalloc(&po, psz*4)); CK(hipMalloc(&pm, psz*4)); CK(hipMalloc(&pl, psz*4));
    std::vector<__half> got((size_t)total*DD);
    const int WS = prop.warpSize, block = 256, wpc = block/WS;
    const int nb  = (total + wpc - 1)/wpc;
    const int nb2 = (total*NS + wpc - 1)/wpc;
    const size_t shm = (size_t)WS*8*sizeof(float);

    auto run1 = [&](){ attn_ws<<<nb, block, shm>>>(dq,dk,dv,dout,total,DD,TOPK,scale); };
    auto run2 = [&](){
      attn_ws_split<<<nb2, block, shm>>>(dq,dk,dv,po,pm,pl,total,DD,TOPK,NS,scale);
      attn_ws_merge<<<nb, block, shm>>>(po,pm,pl,dout,total,DD,NS);
    };
    for (int impl = 1; impl <= 2; ++impl) {
      auto run = [&](){ if (impl==1) run1(); else run2(); };
      hipError_t e = hipGetLastError();
      run(); e = hipDeviceSynchronize();
      if (e) { printf("{\"op\":\"qsa_sparse_attn\",\"T\":%d,\"TOPK\":%d,\"impl\":\"%s\",\"status\":\"HWFault\",\"err\":\"%s\"}\n",
                     T,TOPK, impl==1?"v3_wave64":"v4_wave64_splitK4", hipGetErrorString(e)); continue; }
      CK(hipMemcpy(got.data(), dout, got.size()*2, hipMemcpyDeviceToHost));
      double mx = 0;
      for (size_t i = 0; i < got.size(); ++i) mx = std::max(mx, fabs((double)__half2float(got[i])-refo[i]));
      for (int i = 0; i < 10; ++i) run();
      CK(hipDeviceSynchronize());
      hipEvent_t a,b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
      std::vector<double> ts;
      for (int r = 0; r < 9; ++r) {
        if (pressure) CK(hipMemset(dpress, 0, PB));
        CK(hipEventRecord(a));
        for (int i = 0; i < 20; ++i) run();
        CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
        float ms=0; CK(hipEventElapsedTime(&ms,a,b)); ts.push_back(ms/20.0);
      }
      double ms = median(ts);
      double bytes = ((double)TOPK*DD*2*2 + (double)total*DD*2*2);
      printf("{\"op\":\"qsa_sparse_attn\",\"T\":%d,\"HQ\":%d,\"D\":%d,\"TOPK\":%d,\"impl\":\"%s\",\"ms\":%.4f,\"gbps\":%.2f,\"maxAbsErr\":%.3e,\"pressure\":%d}\n",
             T,HQ,DD,TOPK, impl==1?"v3_wave64":"v4_wave64_splitK4", ms, bytes/1e9/(ms*1e-3), mx, pressure);
      CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
    }
    CK(hipFree(dq)); CK(hipFree(dk)); CK(hipFree(dv)); CK(hipFree(dout));
    CK(hipFree(po)); CK(hipFree(pm)); CK(hipFree(pl));
  }
  printf("{\"status\":\"done\"}\n");
  return 0;
}
