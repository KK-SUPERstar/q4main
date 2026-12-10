// Router, second generation. The first round showed the mystery 260 us was
// not the dot product at all: dot alone is 11.2 us and the single-threaded
// top-8 scan costs 36.6 us. Both parts are badly written, not badly shaped.
// v2 does: uint4-vectorised row-per-CTA dot, and a warp-level top-8 whose
// reduction is 5 shuffles + 1 barrier per selection instead of 8 barriers.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>
#include <functional>

#define CK(x) do{ hipError_t e=(x); if(e){printf("ERR %s @%d\n",hipGetErrorString(e),__LINE__);exit(1);} }while(0)
static double median(std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; }

// row per CTA, 8 contiguous halves (uint4 = 16 B) per thread per step
__global__ void dot_row_vec(const __half* __restrict__ W, const __half* __restrict__ x,
                            float* __restrict__ logits, int K) {
  const int e = blockIdx.x;
  const __half* w = W + (size_t)e*K;
  const int tid = threadIdx.x, nt = blockDim.x;
  float s = 0.f;
  const int per = 8;
  const int steps = K / (nt*per);
  const uint4* wv = (const uint4*)w;
  const uint4* xv = (const uint4*)x;
  const int nv = K/8;
  for (int i = tid; i < nv; i += nt) {
    uint4 a = wv[i], b = xv[i];
    const __half2* ah = (const __half2*)&a;
    const __half2* bh = (const __half2*)&b;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      __half2 p = __hmul2(ah[j], bh[j]);
      s += __low2float(p) + __high2float(p);
    }
  }
  (void)steps;
  __shared__ float sh[256];
  sh[tid] = s; __syncthreads();
  for (int off = nt/2; off > 0; off >>= 1) { if (tid < off) sh[tid] += sh[tid+off]; __syncthreads(); }
  if (tid == 0) logits[e] = sh[0];
}

// warp-level top-8 over E=256 logits, 256 threads = 8 warps
__global__ void topk_warp(const float* __restrict__ logits, int* __restrict__ idx,
                          float* __restrict__ val, int E, int KEEP) {
  const int WS = warpSize;
  const int lane = threadIdx.x & (WS-1);
  const int wid = threadIdx.x / WS;
  const int nw = blockDim.x / WS;
  __shared__ float sv[8][2];           // [warp][val, idx]
  __shared__ float sel_v[8];
  __shared__ int sel_i[8];
  float mine = -1e30f;
  int myi = -1;
  if (threadIdx.x < E) { mine = logits[threadIdx.x]; myi = threadIdx.x; }

  for (int t = 0; t < KEEP; ++t) {
    float v = mine; int i = myi;
    #pragma unroll
    for (int off = WS/2; off > 0; off >>= 1) {
      float ov = __shfl_xor(v, off);
      int   oi = __shfl_xor(i, off);
      if (ov > v) { v = ov; i = oi; }
    }
    if (lane == 0) { sv[wid][0] = v; sv[wid][1] = (float)i; }
    __syncthreads();
    if (threadIdx.x == 0) {
      float bv = -1e30f; int bi = -1;
      for (int w = 0; w < nw; ++w) if (sv[w][0] > bv) { bv = sv[w][0]; bi = (int)sv[w][1]; }
      sel_v[t] = bv; sel_i[t] = bi;
    }
    __syncthreads();
    if (myi == sel_i[t] && sel_i[t] >= 0) { mine = -1e30f; myi = -1; }
  }
  if (threadIdx.x < KEEP) { val[threadIdx.x] = sel_v[threadIdx.x]; idx[threadIdx.x] = sel_i[threadIdx.x]; }
}

// whole route in one launch: dot then top-8 with a grid-wide barrier is not
// available, so keep 2 launches but let the second be cheap.
int main(int argc, char** argv) {
  int dev = (argc > 1) ? atoi(argv[1]) : 0;
  int pressure = (argc > 2 && !strcmp(argv[2], "pressure"));
  CK(hipSetDevice(dev));
  hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, dev));
  const size_t PB = (size_t)512 << 20;
  float* dpress = nullptr;
  if (pressure) { CK(hipMalloc(&dpress, PB)); CK(hipMemset(dpress, 0, PB)); }

  const int E = 256, K = 2048;
  std::vector<__half> W((size_t)E*K), x(K);
  srand(17); for (auto& v : W) v = __float2half((rand()%200-100)/400.f);
  for (auto& v : x) v = __float2half((rand()%200-100)/300.f);
  __half *dW,*dx; float* dlog; int* didx; float* dval;
  CK(hipMalloc(&dW,(size_t)E*K*2)); CK(hipMalloc(&dx,K*2));
  CK(hipMalloc(&dlog,E*4)); CK(hipMalloc(&didx,8*4)); CK(hipMalloc(&dval,8*4));
  CK(hipMemcpy(dW,W.data(),(size_t)E*K*2,hipMemcpyHostToDevice));
  CK(hipMemcpy(dx,x.data(),K*2,hipMemcpyHostToDevice));

  std::vector<float> refl(E);
  for (int e = 0; e < E; ++e) { double s=0; for (int k=0;k<K;++k) s+=(double)__half2float(W[(size_t)e*K+k])*__half2float(x[k]); refl[e]=(float)s; }
  std::vector<int> rord(E); for (int i=0;i<E;++i) rord[i]=i;
  std::sort(rord.begin(), rord.end(), [&](int a,int b){ return refl[a] > refl[b]; });

  double wbytes = (double)E*K*2 + K*2;
  auto bench = [&](const char* nm, int arg, std::function<void()> run, double bytes, int check){
    run(); CK(hipDeviceSynchronize());
    double mx = 0;
    if (check == 1) {
      std::vector<float> hl(E); CK(hipMemcpy(hl.data(), dlog, E*4, hipMemcpyDeviceToHost));
      for (int i=0;i<E;++i) mx = std::max(mx, fabs((double)hl[i]-refl[i]));
    } else if (check == 2) {
      std::vector<float> hv(8); std::vector<int> hi(8);
      CK(hipMemcpy(hv.data(), dval, 32, hipMemcpyDeviceToHost));
      CK(hipMemcpy(hi.data(), didx, 32, hipMemcpyDeviceToHost));
      int bad = 0;
      for (int i=0;i<8;++i) {
        if (hi[i] != rord[i]) ++bad;
        else mx = std::max(mx, fabs((double)hv[i]-refl[hi[i]]));
      }
      if (bad) { printf("  topk mismatch %d/8 got %d,%d,%d exp %d,%d,%d\n", bad, hi[0],hi[1],hi[2], rord[0],rord[1],rord[2]); mx = -1; }
    }
    for (int i=0;i<10;++i) run(); CK(hipDeviceSynchronize());
    hipEvent_t a,b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    std::vector<double> ts;
    for (int r=0;r<9;++r) {
      if (pressure) CK(hipMemset(dpress,0,PB));
      CK(hipEventRecord(a)); for (int i=0;i<20;++i) run();
      CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
      float ms=0; CK(hipEventElapsedTime(&ms,a,b)); ts.push_back(ms/20.0);
    }
    double ms = median(ts);
    printf("{\"op\":\"router_v2\",\"part\":\"%s\",\"arg\":%d,\"us\":%.2f,\"gbps\":%.2f,\"maxAbsErr\":%.3e,\"pressure\":%d}\n",
           nm, arg, ms*1000, bytes/1e9/(ms*1e-3), mx, pressure);
    CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
  };

  bench("dot_row_vec_256t", 256, [&](){ dot_row_vec<<<E,256>>>(dW,dx,dlog,K); }, wbytes, 1);
  bench("dot_row_vec_512t", 512, [&](){ dot_row_vec<<<E,512>>>(dW,dx,dlog,K); }, wbytes, 1);
  bench("topk_warp_256t", 256, [&](){ topk_warp<<<1,256>>>(dlog,didx,dval,E,8); }, E*4.0, 2);
  bench("full_v2_rowvec_topkwarp", 0, [&](){ dot_row_vec<<<E,256>>>(dW,dx,dlog,K); topk_warp<<<1,256>>>(dlog,didx,dval,E,8); }, wbytes, 1);
  printf("{\"status\":\"done\"}\n");
  return 0;
}
