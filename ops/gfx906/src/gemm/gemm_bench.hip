// gfx906 dense FP16 GEMM baseline via rocBLAS/hipBLAS (official math library), Qwen4 FFN shapes.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

#define CK(x) do { hipError_t _e=(x); if(_e!=hipSuccess){ \
  printf("{\"error\":\"%s\",\"line\":%d,\"msg\":\"%s\"}\n", #x, __LINE__, hipGetErrorString(_e)); exit(1);} } while(0)
#define CKB(x) do { hipblasStatus_t _s=(x); if(_s!=HIPBLAS_STATUS_SUCCESS){ \
  printf("{\"error\":\"hipblas\",\"code\":%d,\"line\":%d}\n",(int)_s,__LINE__); exit(1);} } while(0)

static double median(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size() / 2];
}

int main(int argc, char** argv) {
  int dev = (argc > 1) ? atoi(argv[1]) : 0;
  CK(hipSetDevice(dev));
  hipblasHandle_t hb; CKB(hipblasCreate(&hb));

  const int N = 2048, K = 2048;           // Qwen4 mlp.experts gate_up per expert (one half)
  const int Ms[] = {1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048};

  size_t maxM = 2048;
  __half* dA = nullptr; __half* dB = nullptr; float* dC = nullptr;
  CK(hipMalloc(&dA, maxM * K * sizeof(__half)));
  CK(hipMalloc(&dB, (size_t)K * N * sizeof(__half)));
  CK(hipMalloc(&dC, maxM * N * sizeof(float)));
  CK(hipMemset(dA, 0, maxM * K * sizeof(__half)));
  CK(hipMemset(dB, 0, (size_t)K * N * sizeof(__half)));

  hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
  const float alpha = 1.f, beta = 0.f;

  for (int mi = 0; mi < 10; ++mi) {
    int M = Ms[mi];
    auto call = [&]() {
      CKB(hipblasGemmEx(hb, HIPBLAS_OP_T, HIPBLAS_OP_N, N, M, K,
                        &alpha, dB, HIPBLAS_R_16F, K,
                        dA, HIPBLAS_R_16F, K,
                        &beta, dC, HIPBLAS_R_32F, N,
                        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    };
    for (int i = 0; i < 10; i++) call();
    CK(hipDeviceSynchronize());
    std::vector<double> ts;
    for (int r = 0; r < 9; ++r) {
      CK(hipEventRecord(e0));
      for (int i = 0; i < 20; i++) call();
      CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
      float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
      ts.push_back(ms / 20.0);
    }
    double ms = median(ts);
    double flops = 2.0 * M * N * K;
    printf("{\"bench\":\"dense_gemm_fp16\",\"M\":%d,\"N\":%d,\"K\":%d,\"ms\":%.4f,\"us\":%.1f,"
           "\"tflops\":%.2f,\"pctOf26_5\":%.1f}\n",
           M, N, K, ms, ms * 1000.0, flops / (ms * 1e-3) / 1e12,
           100.0 * (flops / (ms * 1e-3) / 1e12) / 26.5);
  }

  CKB(hipblasDestroy(hb));
  CK(hipFree(dA)); CK(hipFree(dB)); CK(hipFree(dC));
  printf("{\"status\":\"done\"}\n");
  return 0;
}
