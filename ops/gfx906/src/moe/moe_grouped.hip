// gfx906 MoE grouped GEMV: host-loop launches vs single fused launch, M tokens per expert.
// W: [E, N, K] fp16 ; X: [E, M, K] fp16 ; Y: [E, M, N] fp32
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>

#define CK(x) do { hipError_t _e=(x); if(_e!=hipSuccess){ \
  printf("{\"error\":\"%s\",\"line\":%d,\"msg\":\"%s\"}\n", #x, __LINE__, hipGetErrorString(_e)); exit(1);} } while(0)

// reference: one row per CTA, M tokens
template <int M, int ROWS>
__global__ void moe_fused(const __half* __restrict__ W, const __half* __restrict__ X,
                          float* __restrict__ Y, int N, int K) {
  constexpr int TPR = 256 / ROWS;
  constexpr int WPR = TPR / 32;
  const int nrb = (N + ROWS - 1) / ROWS;
  const int e = blockIdx.x / nrb;
  const int rb = blockIdx.x - e * nrb;
  const int sub = threadIdx.x & (TPR - 1);
  const int rr = threadIdx.x / TPR;
  const int row = rb * ROWS + rr;
  const int nvec = K >> 3;

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  __shared__ float red[ROWS][WPR][M];
  if (row < N) {
    const uint4* __restrict__ wr = reinterpret_cast<const uint4*>(W) + ((size_t)e * N + row) * nvec;
    const uint4* __restrict__ xr = reinterpret_cast<const uint4*>(X) + (size_t)e * M * nvec;
    for (int i = sub; i < nvec; i += TPR) {
      uint4 w = wr[i];
      const __half2* wh = reinterpret_cast<const __half2*>(&w);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        uint4 xv = xr[m * nvec + i];
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 wf = __half22float2(wh[j]);
          float2 xf = __half22float2(xh[j]);
          a += wf.x * xf.x + wf.y * xf.y;
        }
        acc[m] += a;
      }
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float a = acc[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_down(a, off, 32);
    acc[m] = a;
  }
  if ((threadIdx.x & 31) == 0) {
#pragma unroll
    for (int m = 0; m < M; ++m) red[rr][sub >> 5][m] = acc[m];
  }
  __syncthreads();
  if (sub == 0 && row < N) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float s = red[rr][0][m];
#pragma unroll
      for (int w = 1; w < WPR; ++w) s += red[rr][w][m];
      Y[((size_t)e * M + m) * N + row] = s;
    }
  }
}

// host-loop baseline: one launch per (expert, token)
__global__ void gemv_m1(const __half* __restrict__ W, const __half* __restrict__ x,
                        float* __restrict__ y, int K) {
  const int row = blockIdx.x;
  const int nvec = K >> 3;
  const uint4* __restrict__ wr = reinterpret_cast<const uint4*>(W) + (size_t)row * nvec;
  const uint4* __restrict__ xr = reinterpret_cast<const uint4*>(x);
  float acc = 0.f;
  for (int i = threadIdx.x; i < nvec; i += blockDim.x) {
    uint4 w = wr[i], xv = xr[i];
    const __half2* wh = reinterpret_cast<const __half2*>(&w);
    const __half2* xh = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 wf = __half22float2(wh[j]);
      float2 xf = __half22float2(xh[j]);
      acc += wf.x * xf.x + wf.y * xf.y;
    }
  }
  __shared__ float sm[32];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
  if (lane == 0) sm[warp] = acc;
  __syncthreads();
  if (warp == 0) {
    acc = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
    if (lane == 0) y[row] = acc;
  }
}

static double median(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size() / 2];
}

#ifndef Q4_LIB_MODE
int main(int argc, char** argv) {
  int dev = (argc > 1) ? atoi(argv[1]) : 0;
  CK(hipSetDevice(dev));

  const int E = 8;
  const int N = (argc > 2) ? atoi(argv[2]) : 1024;
  const int K = (argc > 3) ? atoi(argv[3]) : 2048;
  size_t nW = (size_t)E * N * K;
  printf("{\"config\":\"moe\",\"E\":%d,\"N\":%d,\"K\":%d}\n", E, N, K);

  __half* dW = nullptr; __half* dX = nullptr; float* dY = nullptr;
  CK(hipMalloc(&dW, nW * sizeof(__half)));
  CK(hipMalloc(&dX, (size_t)E * 8 * K * sizeof(__half)));
  CK(hipMalloc(&dY, (size_t)E * 8 * N * sizeof(float)));
  CK(hipMemset(dW, 0, nW * sizeof(__half)));
  CK(hipMemset(dX, 0, (size_t)E * 8 * K * sizeof(__half)));

  // per-expert single-token baseline: E launches
  hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));

  auto bench = [&](const char* tag, int M, int variant, double gbytes) {
    std::vector<double> ts;
    auto launch = [&]() {
      if (variant == 0) {                       // host loop, M launches per expert
        for (int e = 0; e < E; ++e)
          for (int m = 0; m < M; ++m)
            gemv_m1<<<N, 256>>>(dW + (size_t)e * N * K, dX + ((size_t)e * M + m) * K,
                                dY + ((size_t)e * M + m) * N, K);
      } else if (variant == 1) {                // fused ROWS=4
        int nrb = (N + 3) / 4;
        if (M == 1) moe_fused<1, 4><<<E * nrb, 256>>>(dW, dX, dY, N, K);
        else if (M == 2) moe_fused<2, 4><<<E * nrb, 256>>>(dW, dX, dY, N, K);
        else if (M == 4) moe_fused<4, 4><<<E * nrb, 256>>>(dW, dX, dY, N, K);
        else moe_fused<8, 4><<<E * nrb, 256>>>(dW, dX, dY, N, K);
      } else {                                  // fused ROWS=1
        if (M == 1) moe_fused<1, 1><<<E * N, 256>>>(dW, dX, dY, N, K);
        else if (M == 2) moe_fused<2, 1><<<E * N, 256>>>(dW, dX, dY, N, K);
        else if (M == 4) moe_fused<4, 1><<<E * N, 256>>>(dW, dX, dY, N, K);
        else moe_fused<8, 1><<<E * N, 256>>>(dW, dX, dY, N, K);
      }
    };
    for (int i = 0; i < 30; i++) launch();
    CK(hipDeviceSynchronize());
    for (int r = 0; r < 9; ++r) {
      CK(hipEventRecord(e0));
      for (int i = 0; i < 20; i++) launch();
      CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
      float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
      ts.push_back(ms / 20.0);
    }
    double ms = median(ts);
    printf("{\"group\":\"moe\",\"M\":%d,\"variant\":\"%s\",\"E\":%d,\"N\":%d,\"K\":%d,"
           "\"ms\":%.4f,\"us\":%.2f,\"wGBps\":%.2f,\"tflops\":%.2f}\n",
           M, tag, E, N, K, ms, ms * 1000.0,
           gbytes / (ms * 1e-3), (double)M * E * N * K * 2 / (ms * 1e-3) / 1e12);
  };

  const double wgb = (double)E * N * K * sizeof(__half) / 1e9;
  for (int M : {1, 2, 4, 8}) {
    bench("loop_launch", M, 0, wgb * M);
    bench("fused_rows1", M, 2, wgb);
    bench("fused_rows4", M, 1, wgb);
  }

  // correctness of fused(M=4,ROWS=4) vs loop baseline
  {
    int M = 4;
    std::vector<__half> hW(nW, __float2half(0.01f));
    std::vector<__half> hX((size_t)E * 8 * K, __float2half(0.02f));
    CK(hipMemcpy(dW, hW.data(), nW * sizeof(__half), hipMemcpyHostToDevice));
    CK(hipMemcpy(dX, hX.data(), (size_t)E * 8 * K * sizeof(__half), hipMemcpyHostToDevice));
    for (int e = 0; e < E; ++e)
      for (int m = 0; m < M; ++m)
        gemv_m1<<<N, 256>>>(dW + (size_t)e * N * K, dX + ((size_t)e * M + m) * K,
                            dY + ((size_t)e * M + m) * N, K);
    CK(hipDeviceSynchronize());
    std::vector<float> ref((size_t)E * M * N);
    CK(hipMemcpy(ref.data(), dY, ref.size() * sizeof(float), hipMemcpyDeviceToHost));
    CK(hipMemset(dY, 0, (size_t)E * 8 * N * sizeof(float)));
    moe_fused<4, 4><<<E * ((N + 3) / 4), 256>>>(dW, dX, dY, N, K);
    CK(hipDeviceSynchronize());
    std::vector<float> got((size_t)E * M * N);
    CK(hipMemcpy(got.data(), dY, got.size() * sizeof(float), hipMemcpyDeviceToHost));
    double mx = 0, sum = 0, den = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
      mx = std::max(mx, (double)fabs(got[i] - ref[i]));
      sum += fabs(got[i] - ref[i]); den += fabs(ref[i]);
    }
    printf("{\"check\":\"fused_vs_loop\",\"M\":4,\"maxAbsErr\":%.3e,\"relErr\":%.3e,\"ref0\":%.6f}\n",
           mx, sum / (den + 1e-12), ref[0]);
  }

  hipFuncAttributes a{};
  CK(hipFuncGetAttributes(&a, (const void*)moe_fused<1, 4>));
  printf("{\"res\":\"moe_fused_m1_r4\",\"regs\":%d,\"lds\":%d}\n", a.numRegs, (int)a.sharedSizeBytes);

  CK(hipFree(dW)); CK(hipFree(dX)); CK(hipFree(dY));
  printf("{\"status\":\"done\"}\n");
  return 0;
}

#endif  // Q4_LIB_MODE
