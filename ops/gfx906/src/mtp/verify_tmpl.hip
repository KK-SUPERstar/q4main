// MTP multi-token verify, K fixed at compile time.
// Previous round: float acc[8] with a runtime index spilled to local memory and
// only reached 1.53x per-token amortisation against an 8x limit. Here K is a
// template parameter, so every accumulator is a register.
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

template <int K>
__global__ void verify_t(const __half* __restrict__ W, const __half* __restrict__ X,
                         __half* __restrict__ O, int N, int KK) {
  const int n = blockIdx.x;
  const int nt = blockDim.x, tid = threadIdx.x;
  const uint4* w = (const uint4*)(W + (size_t)n*KK);
  const int nv = KK/8;
  float acc[K];
  #pragma unroll
  for (int q = 0; q < K; ++q) acc[q] = 0.f;
  // X rows are small (K*4 KiB). Load once into LDS so the inner loop touches
  // only the weight stream plus shared memory.
  extern __shared__ uint4 xs[];
  const int per = (K*nv + nt - 1) / nt;
  for (int i = tid; i < K*nv; i += nt) xs[i] = ((const uint4*)X)[i];
  __syncthreads();
  for (int i = tid; i < nv; i += nt) {
    uint4 a = w[i];
    const __half2* ah = (const __half2*)&a;
    #pragma unroll
    for (int q = 0; q < K; ++q) {
      uint4 b = xs[q*nv + i];
      const __half2* bh = (const __half2*)&b;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        __half2 p = __hmul2(ah[j], bh[j]);
        acc[q] += __low2float(p) + __high2float(p);
      }
    }
  }
  __shared__ float sh[8][256];
  #pragma unroll
  for (int q = 0; q < K; ++q) sh[q][tid] = acc[q];
  __syncthreads();
  #pragma unroll
  for (int q = 0; q < K; ++q) {
    for (int off = nt/2; off > 0; off >>= 1) {
      if (tid < off) sh[q][tid] += sh[q][tid+off];
      __syncthreads();
    }
  }
  if (tid == 0) {
    #pragma unroll
    for (int q = 0; q < K; ++q) O[(size_t)q*N + n] = __float2half(sh[q][0]);
  }
  (void)per;
}

// bytes read by one weight pass, used to report the amortisation honestly
int main(int argc, char** argv) {
  int dev = (argc > 1) ? atoi(argv[1]) : 0;
  int pressure = (argc > 2 && !strcmp(argv[2], "pressure"));
  CK(hipSetDevice(dev));
  hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, dev));
  const size_t PB = (size_t)512 << 20;
  float* dpress = nullptr;
  if (pressure) { CK(hipMalloc(&dpress, PB)); CK(hipMemset(dpress, 0, PB)); }

  const int N = 248320, KK = 2048;
  __half* dW; CK(hipMalloc(&dW, (size_t)N*KK*2));
  // non-zero so the numerics are not trivially zero
  {
    std::vector<__half> h((size_t)N*KK);
    srand(37);
    for (auto& v : h) v = __float2half((rand()%200-100)/400.f);
    CK(hipMemcpy(dW, h.data(), (size_t)N*KK*2, hipMemcpyHostToDevice));
  }

  const int Ks[] = {1, 2, 4, 8};
  for (int ki = 0; ki < 4; ++ki) {
    int K = Ks[ki];
    __half *dX, *dO;
    CK(hipMalloc(&dX, (size_t)K*KK*2)); CK(hipMalloc(&dO, (size_t)K*N*2));
    {
      std::vector<__half> hx((size_t)K*KK);
      srand(41);
      for (auto& v : hx) v = __float2half((rand()%200-100)/300.f);
      CK(hipMemcpy(dX, hx.data(), (size_t)K*KK*2, hipMemcpyHostToDevice));
    }
    // reference for a few rows only (full 248320 x K on host is pointless)
    const int CHK = 8;
    std::vector<double> ref((size_t)K*CHK);
    {
      std::vector<__half> hw((size_t)CHK*KK), hx((size_t)K*KK);
      CK(hipMemcpy(hw.data(), dW, (size_t)CHK*KK*2, hipMemcpyDeviceToHost));
      CK(hipMemcpy(hx.data(), dX, (size_t)K*KK*2, hipMemcpyDeviceToHost));
      for (int q = 0; q < K; ++q)
        for (int n = 0; n < CHK; ++n) {
          double s = 0;
          for (int j = 0; j < KK; ++j)
            s += (double)__half2float(hw[(size_t)n*KK+j]) * __half2float(hx[(size_t)q*KK+j]);
          ref[(size_t)q*CHK + n] = s;
        }
    }
    const size_t shm = (size_t)K*KK*2 > 32768 ? 32768 : (size_t)K*KK*2;
    for (int th = 0; th < 2; ++th) {
      int nt = th == 0 ? 256 : 128;
      auto run = [&](){
        switch (K) {
          case 1: verify_t<1><<<N, nt, shm>>>(dW, dX, dO, N, KK); break;
          case 2: verify_t<2><<<N, nt, shm>>>(dW, dX, dO, N, KK); break;
          case 4: verify_t<4><<<N, nt, shm>>>(dW, dX, dO, N, KK); break;
          default: verify_t<8><<<N, nt, shm>>>(dW, dX, dO, N, KK); break;
        }
      };
      run(); CK(hipDeviceSynchronize());
      std::vector<__half> got((size_t)K*N);
      CK(hipMemcpy(got.data(), dO, (size_t)K*N*2, hipMemcpyDeviceToHost));
      double mx = 0;
      for (int q = 0; q < K; ++q)
        for (int n = 0; n < CHK; ++n)
          mx = std::max(mx, fabs((double)__half2float(got[(size_t)q*N+n]) - ref[(size_t)q*CHK+n]));
      for (int i=0;i<5;++i) run(); CK(hipDeviceSynchronize());
      hipEvent_t a,b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
      std::vector<double> ts;
      for (int r=0;r<9;++r) {
        if (pressure) CK(hipMemset(dpress,0,PB));
        CK(hipEventRecord(a)); for (int i=0;i<20;++i) run();
        CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
        float ms=0; CK(hipEventElapsedTime(&ms,a,b)); ts.push_back(ms/20.0);
      }
      double ms = median(ts);
      double bytes = (double)N*KK*2 + (double)K*KK*2 + (double)K*N*2;
      printf("{\"op\":\"mtp_verify_tmpl\",\"K\":%d,\"N\":%d,\"Kdim\":%d,\"threads\":%d,\"us\":%.2f,\"gbps\":%.2f,\"us_per_tok\":%.2f,\"maxAbsErr\":%.3e,\"pressure\":%d}\n",
             K, N, KK, nt, ms*1000, bytes/1e9/(ms*1e-3), ms*1000/K, mx, pressure);
      CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
    }
    CK(hipFree(dX)); CK(hipFree(dO));
  }
  CK(hipFree(dW));
  printf("{\"status\":\"done\"}\n");
  return 0;
}
