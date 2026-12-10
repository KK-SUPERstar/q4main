// MoE expert MLP, M=1: gate_up [1024,2048] -> SiLU(gate)*up -> down [2048,512]
// Three schedules compared on the same weights:
//   A  two kernels, 8 CTA/expert on gate_up, 8 CTA/expert on down
//      (intermediate 512 floats land in global; only 2 KiB, expected L2-resident)
//   A' two kernels, gate[i] and up[i] computed in the same CTA so SiLU closes
//      locally and only the 512-wide activation is written
//   B  fully fused, one CTA per expert, 1024 threads, activation in LDS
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

__device__ __forceinline__ float silu(float v){ return v/(1.f+__expf(-v)); }

__global__ void gate_up_a(const __half* W, const __half* x, __half* y, int E, int OUT, int K, int BPE) {
  int e = blockIdx.x / BPE, b = blockIdx.x % BPE;
  int n = b*(OUT/BPE) + threadIdx.x;                    // one output per thread
  if (n >= OUT) return;
  const __half* w = W + ((size_t)e*OUT + n)*K;
  float s = 0.f;
  for (int k = 0; k < K; ++k) s += __half2float(w[k])*__half2float(x[k]);
  y[(size_t)e*OUT + n] = __float2half(s);
}
__global__ void act_mid_a(const __half* y, float* mid, int E, int I) {
  int idx = blockIdx.x*blockDim.x + threadIdx.x;
  if (idx >= E*I) return;
  int e = idx / I, i = idx % I;
  float g = __half2float(y[(size_t)e*2*I + i]);
  float u = __half2float(y[(size_t)e*2*I + I + i]);
  mid[idx] = silu(g)*u;
}
__global__ void down_a(const __half* W, const float* mid, __half* o, int E, int OUT, int I, int BPE) {
  int e = blockIdx.x / BPE, b = blockIdx.x % BPE;
  int n = b*(OUT/BPE) + threadIdx.x;
  if (n >= OUT) return;
  const __half* w = W + ((size_t)e*OUT + n)*I;
  const float* m = mid + (size_t)e*I;
  float s = 0.f;
  for (int i = 0; i < I; ++i) s += __half2float(w[i])*m[i];
  o[(size_t)e*OUT + n] = __float2half(s);
}
// A': each CTA takes 128 (gate,up) pairs -> 256 outputs
__global__ void gate_up_pair(const __half* W, const __half* x, float* mid, int E, int I, int K, int BPE) {
  int e = blockIdx.x / BPE, b = blockIdx.x % BPE;
  int i = b*(I/BPE) + (threadIdx.x % (I/BPE));
  bool isUp = threadIdx.x >= (I/BPE);
  int n = i + (isUp ? I : 0);
  const __half* w = W + ((size_t)e*2*I + n)*K;
  float s = 0.f;
  for (int k = 0; k < K; ++k) s += __half2float(w[k])*__half2float(x[k]);
  extern __shared__ float sm[];
  sm[(isUp ? (I/BPE) : 0) + (threadIdx.x % (I/BPE))] = s;
  __syncthreads();
  if (!isUp && threadIdx.x < (I/BPE)) {
    int j = threadIdx.x;
    mid[(size_t)e*I + b*(I/BPE) + j] = silu(sm[j])*sm[(I/BPE)+j];
  }
}
// B: one CTA per expert, 1024 threads, activation in LDS
__global__ void mlp_fused(const __half* Wgu, const __half* Wd, const __half* x, __half* o,
                          int I, int K, int OUT) {
  __shared__ float act[512];
  __shared__ float xs[2048];
  for (int k = threadIdx.x; k < K; k += blockDim.x) xs[k] = __half2float(x[k]);
  __syncthreads();
  const int e = blockIdx.x;
  // gate_up: 2I outputs, one per thread (blockDim = 2I = 1024)
  int n = threadIdx.x;
  const __half* w = Wgu + ((size_t)e*2*I + n)*K;
  float s = 0.f;
  for (int k = 0; k < K; ++k) s += __half2float(w[k])*xs[k];
  __shared__ float gv[512], uv[512];
  if (n < I) gv[n] = s; else uv[n-I] = s;
  __syncthreads();
  if (n < I) act[n] = silu(gv[n])*uv[n];
  __syncthreads();
  // down: OUT outputs, two per thread
  for (int t = 0; t < 2; ++t) {
    int on = threadIdx.x + t*blockDim.x;
    if (on >= OUT) break;
    const __half* dw = Wd + ((size_t)e*OUT + on)*I;
    float acc = 0.f;
    for (int i = 0; i < I; ++i) acc += __half2float(dw[i])*act[i];
    o[(size_t)e*OUT + on] = __float2half(acc);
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

  const int E = 8, I = 512, K = 2048, OUT = 2048;   // top-8 experts, M=1
  std::vector<__half> Wgu((size_t)E*2*I*K), Wd((size_t)E*OUT*I), x(K);
  srand(19);
  for (auto& v : Wgu) v = __float2half((rand()%200-100)/600.f);
  for (auto& v : Wd) v = __float2half((rand()%200-100)/600.f);
  for (auto& v : x) v = __float2half((rand()%200-100)/300.f);
  __half *dgu,*dd,*dx,*do1,*do2,*do3,*dy; float* dmid;
  CK(hipMalloc(&dgu,(size_t)E*2*I*K*2)); CK(hipMalloc(&dd,(size_t)E*OUT*I*2)); CK(hipMalloc(&dx,K*2));
  CK(hipMalloc(&do1,(size_t)E*OUT*2)); CK(hipMalloc(&do2,(size_t)E*OUT*2)); CK(hipMalloc(&do3,(size_t)E*OUT*2));
  CK(hipMalloc(&dy,(size_t)E*2*I*2)); CK(hipMalloc(&dmid,(size_t)E*I*4));
  CK(hipMemcpy(dgu,Wgu.data(),(size_t)E*2*I*K*2,hipMemcpyHostToDevice));
  CK(hipMemcpy(dd,Wd.data(),(size_t)E*OUT*I*2,hipMemcpyHostToDevice));
  CK(hipMemcpy(dx,x.data(),K*2,hipMemcpyHostToDevice));

  // reference on host, expert 0 only for error check
  std::vector<float> ref(E*OUT);
  for (int e = 0; e < E; ++e) {
    std::vector<double> act(I);
    for (int i = 0; i < I; ++i) {
      double g=0,u=0; for (int k=0;k<K;++k){ float xv=__half2float(x[k]); g+=(double)__half2float(Wgu[((size_t)e*2*I+i)*K+k])*xv; u+=(double)__half2float(Wgu[((size_t)e*2*I+I+i)*K+k])*xv; }
      double sv = (float)g; act[i] = (sv/(1.0+exp(-sv)))*(float)u;
    }
    for (int o2 = 0; o2 < OUT; ++o2) { double s2=0; for (int i=0;i<I;++i) s2 += (double)__half2float(Wd[((size_t)e*OUT+o2)*I+i])*act[i]; ref[e*OUT+o2]=(float)s2; }
  }

  const int bpe = 8;
  auto runA = [&](){
    gate_up_a<<<E*bpe, 128>>>(dgu,dx,dy,E,2*I,K,bpe);
    act_mid_a<<<(E*I+255)/256,256>>>(dy,dmid,E,I);
    down_a<<<E*bpe, 256>>>(dd,dmid,do1,E,OUT,I,bpe);
  };
  auto runA2 = [&](){
    gate_up_pair<<<E*4, 256, 2*128*sizeof(float)>>>(dgu,dx,dmid,E,I,K,4);
    down_a<<<E*bpe, 256>>>(dd,dmid,do2,E,OUT,I,bpe);
  };
  auto runB = [&](){ mlp_fused<<<E, 1024>>>(dgu,dd,dx,do3,I,K,OUT); };

  struct { const char* nm; std::function<void()> f; __half* out; } cases[] = {
    {"A_split_bpe8", runA, do1}, {"A2_pair_silu_in_cta", runA2, do2}, {"B_fused_lds_1cta", runB, do3}
  };
  double bytes = (double)E*(2.0*I*K + (double)OUT*I)*2 + K*2 + (double)E*OUT*2;
  for (auto& c : cases) {
    c.f(); hipError_t e = hipDeviceSynchronize();
    if (e) { printf("{\"op\":\"moe_mlp_m1\",\"impl\":\"%s\",\"status\":\"ERR\",\"err\":\"%s\"}\n", c.nm, hipGetErrorString(e)); continue; }
    std::vector<__half> got(E*OUT);
    CK(hipMemcpy(got.data(), c.out, (size_t)E*OUT*2, hipMemcpyDeviceToHost));
    double mx = 0; for (int i = 0; i < E*OUT; ++i) mx = std::max(mx, fabs((double)__half2float(got[i]) - ref[i]));
    for (int i=0;i<10;++i) c.f(); CK(hipDeviceSynchronize());
    hipEvent_t a,b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    std::vector<double> ts;
    for (int r=0;r<9;++r) {
      if (pressure) CK(hipMemset(dpress,0,PB));
      CK(hipEventRecord(a)); for (int i=0;i<20;++i) c.f();
      CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
      float ms=0; CK(hipEventElapsedTime(&ms,a,b)); ts.push_back(ms/20.0);
    }
    double ms = median(ts);
    printf("{\"op\":\"moe_mlp_m1\",\"E\":%d,\"I\":%d,\"K\":%d,\"OUT\":%d,\"impl\":\"%s\",\"us\":%.2f,\"gbps\":%.2f,\"maxAbsErr\":%.3e,\"pressure\":%d}\n",
           E,I,K,OUT, c.nm, ms*1000, bytes/1e9/(ms*1e-3), mx, pressure);
    CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
  }
  printf("{\"status\":\"done\"}\n");
  return 0;
}
