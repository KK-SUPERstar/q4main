// MoE Router attribution: why does the full route cost 260 us when the same
// 1 MiB weight read in the GEMV benchmark costs 8 us?
// Decomposed into: (a) dot only, several CTA layouts; (b) topk only; (c) full.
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

// one CTA per expert row, threads cooperatively reduce K
__global__ void dot_row_cta(const __half* W, const __half* x, float* logits, int E, int K) {
  int e = blockIdx.x;
  float s = 0.f;
  for (int k = threadIdx.x; k < K; k += blockDim.x) s += __half2float(W[(size_t)e*K+k])*__half2float(x[k]);
  __shared__ float sh[256];
  sh[threadIdx.x] = s;
  __syncthreads();
  for (int off = blockDim.x/2; off > 0; off >>= 1) { if (threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x+off]; __syncthreads(); }
  if (threadIdx.x == 0) logits[e] = sh[0];
}
// grid-stride over experts: nblk CTAs, each takes E/nblk rows
__global__ void dot_grid(const __half* W, const __half* x, float* logits, int E, int K, int nblk) {
  for (int e = blockIdx.x; e < E; e += nblk) {
    float s = 0.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) s += __half2float(W[(size_t)e*K+k])*__half2float(x[k]);
    __shared__ float sh[256];
    sh[threadIdx.x] = s; __syncthreads();
    for (int off = blockDim.x/2; off > 0; off >>= 1) { if (threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x+off]; __syncthreads(); }
    if (threadIdx.x == 0) logits[e] = sh[0];
  }
}
// top8 out of E logits, single thread insertion
__global__ void topk8(const float* logits, int* idx, float* val, int E) {
  if (threadIdx.x || blockIdx.x) return;
  float bv[8]; int bi[8];
  for (int i = 0; i < 8; ++i) { bv[i] = -1e30f; bi[i] = -1; }
  for (int e = 0; e < E; ++e) {
    float v = logits[e];
    if (v <= bv[7]) continue;
    int p = 7;
    while (p > 0 && bv[p-1] < v) { bv[p] = bv[p-1]; bi[p] = bi[p-1]; --p; }
    bv[p] = v; bi[p] = e;
  }
  for (int i = 0; i < 8; ++i) { val[i] = bv[i]; idx[i] = bi[i]; }
}
// top8 fully parallel across 256 threads then reduce
__global__ void topk8_par(const float* logits, int* idx, float* val, int E) {
  __shared__ float sv[256]; __shared__ int si[256];
  float lv = -1e30f; int li = -1;
  if (threadIdx.x < E) { lv = logits[threadIdx.x]; li = threadIdx.x; }
  sv[threadIdx.x] = lv; si[threadIdx.x] = li; __syncthreads();
  for (int t = 0; t < 8; ++t) {
    float bv = -1e30f; int bi = -1;
    for (int i = threadIdx.x; i < E; i += blockDim.x) if (sv[i] > bv) { bv = sv[i]; bi = si[i]; }
    __shared__ float rb[256]; __shared__ int ri[256];
    rb[threadIdx.x] = bv; ri[threadIdx.x] = bi; __syncthreads();
    for (int off = blockDim.x/2; off > 0; off >>= 1) {
      if (threadIdx.x < off && rb[threadIdx.x+off] > rb[threadIdx.x]) { rb[threadIdx.x] = rb[threadIdx.x+off]; ri[threadIdx.x] = ri[threadIdx.x+off]; }
      __syncthreads();
    }
    if (threadIdx.x == 0) { val[t] = rb[0]; idx[t] = ri[0]; sv[ri[0]] = -1e30f; }
    __syncthreads();
  }
}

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
  std::vector<int> rord(E); for (int i=0;i<E;++i) rord[i]=i;
  for (int e = 0; e < E; ++e) { double s=0; for (int k=0;k<K;++k) s += (double)__half2float(W[(size_t)e*K+k])*__half2float(x[k]); refl[e]=(float)s; }
  std::sort(rord.begin(), rord.end(), [&](int a,int b){ return refl[a] > refl[b]; });

  auto bench = [&](const char* name, int arg, std::function<void()> run, double bytes, bool check){
    run(); CK(hipDeviceSynchronize());
    double mx = 0;
    if (check) {
      std::vector<float> hl(E); CK(hipMemcpy(hl.data(), dlog, E*4, hipMemcpyDeviceToHost));
      for (int i=0;i<E;++i) mx = std::max(mx, fabs((double)hl[i]-refl[i]));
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
    printf("{\"op\":\"router_part\",\"part\":\"%s\",\"arg\":%d,\"us\":%.2f,\"gbps\":%.2f,\"maxAbsErr\":%.3e,\"pressure\":%d}\n",
           name, arg, ms*1000, bytes/1e9/(ms*1e-3), mx, pressure);
    CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
  };

  double wbytes = (double)E*K*2 + K*2;
  bench("dot_row_cta_256t", 256, [&](){ dot_row_cta<<<E,256>>>(dW,dx,dlog,E,K); }, wbytes, true);
  bench("dot_row_cta_128t", 128, [&](){ dot_row_cta<<<E,128>>>(dW,dx,dlog,E,K); }, wbytes, true);
  int grids[] = {1, 8, 32, 64};
  for (int i=0;i<4;++i) {
    int g = grids[i];
    char nm[64]; snprintf(nm,64,"dot_grid_%dcta",g);
    bench(nm, g, [&](){ dot_grid<<<g,256>>>(dW,dx,dlog,E,K,g); }, wbytes, true);
  }
  bench("topk8_serial_1thread", 1, [&](){ topk8<<<1,1>>>(dlog,didx,dval,E); }, E*4.0, false);
  bench("topk8_parallel_256t", 256, [&](){ topk8_par<<<1,256>>>(dlog,didx,dval,E); }, E*4.0, false);
  bench("full_2launch_row_cta", 0, [&](){ dot_row_cta<<<E,256>>>(dW,dx,dlog,E,K); topk8<<<1,1>>>(dlog,didx,dval,E); }, wbytes, true);

  printf("{\"status\":\"done\"}\n");
  return 0;
}
