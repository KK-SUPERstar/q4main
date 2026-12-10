// MTP fc_embedding, row-per-CTA vectorised. The fused 1-CTA-per-thread version
// measured 620 us for 16 MiB (27 GB/s) because each thread walked a row of
// 2048 halves serially. Here each row is split across 256 threads with uint4
// loads, and the two matrices share the same x tile in LDS.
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

__device__ __forceinline__ float dot_v4(const uint4* a, const uint4* b, int nv) {
  float s = 0.f;
  for (int i = 0; i < nv; ++i) {
    uint4 aa = a[i], bb = b[i];
    const __half2* ah = (const __half2*)&aa;
    const __half2* bh = (const __half2*)&bb;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      __half2 p = __hmul2(ah[j], bh[j]);
      s += __low2float(p) + __high2float(p);
    }
  }
  return s;
}

__global__ void fc1_row(const __half* __restrict__ W, const __half* __restrict__ x,
                        __half* __restrict__ o, int K) {
  const int n = blockIdx.x, nt = blockDim.x, tid = threadIdx.x;
  const uint4* w = (const uint4*)(W + (size_t)n*K);
  const uint4* xv = (const uint4*)x;
  const int nv = K/8;
  float s = 0.f;
  for (int i = tid; i < nv; i += nt) {
    uint4 aa = w[i], bb = xv[i];
    const __half2* ah = (const __half2*)&aa;
    const __half2* bh = (const __half2*)&bb;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { __half2 p = __hmul2(ah[j], bh[j]); s += __low2float(p)+__high2float(p); }
  }
  __shared__ float sh[512];
  sh[tid] = s; __syncthreads();
  for (int off = nt/2; off > 0; off >>= 1) { if (tid < off) sh[tid] += sh[tid+off]; __syncthreads(); }
  if (tid == 0) o[n] = __float2half(sh[0]);
}

// both matrices in one CTA: same x uint4 reused, halves x traffic and one launch
__global__ void fc2_row(const __half* __restrict__ W0, const __half* __restrict__ W1,
                        const __half* __restrict__ x, __half* __restrict__ o0,
                        __half* __restrict__ o1, int K) {
  const int n = blockIdx.x, nt = blockDim.x, tid = threadIdx.x;
  const uint4* w0 = (const uint4*)(W0 + (size_t)n*K);
  const uint4* w1 = (const uint4*)(W1 + (size_t)n*K);
  const uint4* xv = (const uint4*)x;
  const int nv = K/8;
  float s0 = 0.f, s1 = 0.f;
  for (int i = tid; i < nv; i += nt) {
    uint4 a0 = w0[i], a1 = w1[i], bb = xv[i];
    const __half2* h0 = (const __half2*)&a0;
    const __half2* h1 = (const __half2*)&a1;
    const __half2* bh = (const __half2*)&bb;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      __half2 p0 = __hmul2(h0[j], bh[j]);
      __half2 p1 = __hmul2(h1[j], bh[j]);
      s0 += __low2float(p0) + __high2float(p0);
      s1 += __low2float(p1) + __high2float(p1);
    }
  }
  __shared__ float sh0[512], sh1[512];
  sh0[tid] = s0; sh1[tid] = s1; __syncthreads();
  for (int off = nt/2; off > 0; off >>= 1) {
    if (tid < off) { sh0[tid] += sh0[tid+off]; sh1[tid] += sh1[tid+off]; }
    __syncthreads();
  }
  if (tid == 0) { o0[n] = __float2half(sh0[0]); o1[n] = __float2half(sh1[0]); }
}

int main(int argc, char** argv) {
  int dev = (argc > 1) ? atoi(argv[1]) : 0;
  int pressure = (argc > 2 && !strcmp(argv[2], "pressure"));
  CK(hipSetDevice(dev));
  hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, dev));
  const size_t PB = (size_t)512 << 20;
  float* dpress = nullptr;
  if (pressure) { CK(hipMalloc(&dpress, PB)); CK(hipMemset(dpress, 0, PB)); }

  const int N = 2048, K = 2048;
  std::vector<__half> W0((size_t)N*K), W1((size_t)N*K), x(K);
  srand(13); for (auto& v : W0) v = __float2half((rand()%200-100)/500.f);
  for (auto& v : W1) v = __float2half((rand()%200-100)/500.f);
  for (auto& v : x) v = __float2half((rand()%200-100)/300.f);
  __half *d0,*d1,*dx,*o0,*o1;
  CK(hipMalloc(&d0,(size_t)N*K*2)); CK(hipMalloc(&d1,(size_t)N*K*2)); CK(hipMalloc(&dx,K*2));
  CK(hipMalloc(&o0,N*2)); CK(hipMalloc(&o1,N*2));
  CK(hipMemcpy(d0,W0.data(),(size_t)N*K*2,hipMemcpyHostToDevice));
  CK(hipMemcpy(d1,W1.data(),(size_t)N*K*2,hipMemcpyHostToDevice));
  CK(hipMemcpy(dx,x.data(),K*2,hipMemcpyHostToDevice));

  std::vector<float> r0(N), r1(N);
  for (int n = 0; n < N; ++n) { double a=0,b=0; for (int k=0;k<K;++k){ float xv=__half2float(x[k]); a+=(double)__half2float(W0[(size_t)n*K+k])*xv; b+=(double)__half2float(W1[(size_t)n*K+k])*xv; } r0[n]=(float)a; r1[n]=(float)b; }

  for (int impl = 1; impl <= 2; ++impl) {
    auto run = [&](){
      if (impl == 1) { fc1_row<<<N,256>>>(d0,dx,o0,K); fc1_row<<<N,256>>>(d1,dx,o1,K); }
      else fc2_row<<<N,256>>>(d0,d1,dx,o0,o1,K);
    };
    run(); CK(hipDeviceSynchronize());
    std::vector<__half> g0(N), g1(N);
    CK(hipMemcpy(g0.data(),o0,N*2,hipMemcpyDeviceToHost));
    CK(hipMemcpy(g1.data(),o1,N*2,hipMemcpyDeviceToHost));
    double mx = 0;
    for (int i=0;i<N;++i) { mx=std::max(mx,fabs((double)__half2float(g0[i])-r0[i])); mx=std::max(mx,fabs((double)__half2float(g1[i])-r1[i])); }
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
    double bytes = 2.0*N*K*2 + K*2 + 2.0*N*2;
    printf("{\"op\":\"mtp_fc_embedding_v2\",\"N\":%d,\"K\":%d,\"impl\":\"%s\",\"us\":%.2f,\"gbps\":%.2f,\"maxAbsErr\":%.3e,\"pressure\":%d}\n",
           N,K, impl==1?"rowvec_two_launch":"rowvec_fused_share_x", ms*1000, bytes/1e9/(ms*1e-3), mx, pressure);
    CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
  }
  printf("{\"status\":\"done\"}\n");
  return 0;
}
