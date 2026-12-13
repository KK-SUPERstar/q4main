// bench_gemv_sk.hip — 自包含 GEMV 带宽对照（不依赖 torch）
//
// 对照三路：
//   old   : 现仓库 q4_gemv_bf16_nt 的原始访问模式（thread 沿列、K 全链、2B 取数）
//   new   : q4_gemv_bf16_nt_splitk（warp 沿 K、16B 向量、split-K）
//   aten  : 不在本程序内；torch 路径另测
//
// 判据：new 相对 old 的最大相对偏差、5 次重跑逐位一致性、有效带宽 GB/s。
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "q4_gemv_bf16_nt_splitk.hip"

// ---------- 旧内核复刻（与 q4_gemv_bf16_nt.hip 的 gemv_nt_k 同构） ----------
namespace benchold {
using q4gemvsk::to_f;
using q4gemvsk::from_f;

template <int M>
__global__ void gemv_nt_k(const uint16_t* __restrict__ A,
                          const uint16_t* __restrict__ W,
                          uint16_t* __restrict__ C, int K, int N) {
  const int m = blockIdx.y;
  const int n0 = blockIdx.x * 64;
  const int tid = threadIdx.x;
  const int col0 = n0 + tid * 2;
  const bool full = col0 + 1 < N;
  float acc0 = 0.f, acc1 = 0.f;
  if (col0 < N) {
    const uint16_t* __restrict__ w0 = W + (size_t)col0 * K;
    const uint16_t* __restrict__ a = A + (size_t)m * K;
    for (int k = 0; k < K; ++k) {
      const float av = to_f(a[k]);
      acc0 = fmaf(av, to_f(w0[k]), acc0);
      if (full) {
        const uint16_t* __restrict__ w1 = W + (size_t)(col0 + 1) * K;
        acc1 = fmaf(av, to_f(w1[k]), acc1);
      }
    }
  }
  if (col0 < N) C[(size_t)m * N + col0] = from_f(acc0);
  if (full) C[(size_t)m * N + col0 + 1] = from_f(acc1);
}

void launch(const void* A, const void* W, void* C, int M, int K, int N,
            hipStream_t st) {
  dim3 grid((unsigned)((N + 63) / 64), (unsigned)M);
  gemv_nt_k<1><<<grid, 128, 0, st>>>((const uint16_t*)A, (const uint16_t*)W,
                                     (uint16_t*)C, K, N);
}
}  // namespace benchold

// ---------- 填充 ----------
__global__ void fill_k(uint16_t* p, size_t n, uint32_t seed) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t x = (uint32_t)(i * 2654435761u) ^ seed;
  x ^= x >> 13;
  x *= 0x5bd1e995u;
  x ^= x >> 15;
  float v = ((float)(x & 0xFFFFu) / 65536.f - 0.5f) * 0.0625f;
  p[i] = q4gemvsk::from_f(v);
}

static void fill(uint16_t* p, size_t n, uint32_t seed) {
  int t = 256;
  size_t b = (n + t - 1) / t;
  fill_k<<<(unsigned)b, t>>>(p, n, seed);
}

// 主机侧 bf16 → double
static double bf2f(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return (double)f;
}

struct Ctx {
  const void* A;
  const void* W;
  void* C;
  void* S;
  int K, N;
  int which;  // 0=new 1=old
  int Mv;
};

static void run_once(Ctx* c) {
  if (c->which == 0) {
    int rc = q4_gemv_bf16_nt_splitk(c->A, c->W, c->C, c->S, c->Mv, c->K, c->N, 0);
    if (rc != 0) printf("  [ERR] new rc=%d\n", rc);
  } else {
    benchold::launch(c->A, c->W, c->C, c->Mv, c->K, c->N, 0);
  }
}

static double time_ms(Ctx* c, int warm, int iters) {
  for (int i = 0; i < warm; ++i) run_once(c);
  hipDeviceSynchronize();
  hipEvent_t a, b;
  hipEventCreate(&a);
  hipEventCreate(&b);
  hipEventRecord(a, 0);
  for (int i = 0; i < iters; ++i) run_once(c);
  hipEventRecord(b, 0);
  hipEventSynchronize(b);
  float ms = 0.f;
  hipEventElapsedTime(&ms, a, b);
  hipEventDestroy(a);
  hipEventDestroy(b);
  return ms / iters;
}

int main() {
  bool m_invariance_failed = false;
  struct { int N, K; } shapes[] = {
      {2048, 2048}, {4096, 2048}, {512, 2048}, {256, 2048},
      {2048, 512},  {124160, 2048}};
  const int nshapes = sizeof(shapes) / sizeof(shapes[0]);

  hipDeviceProp_t prop{};
  hipGetDeviceProperties(&prop, 0);
  printf("card=%s  CUs=%d  clock=%.0f MHz\n", prop.name, prop.multiProcessorCount,
         prop.clockRate / 1000.0);

  printf("%7s %6s %2s | %9s %8s | %9s %8s | %10s %5s\n", "N", "K", "S",
         "old us", "GB/s", "new us", "GB/s", "reldiff", "bit");
  printf("%s\n", "-------------------------------------------------------------------------------");

  for (int i = 0; i < nshapes; ++i) {
    const int N = shapes[i].N, K = shapes[i].K;
    const size_t nW = (size_t)N * K;
    uint16_t *dA, *dW, *dC1, *dC2;
    float* dScratch;
    hipMalloc(&dA, sizeof(uint16_t) * (size_t)16 * K);
    hipMalloc(&dW, sizeof(uint16_t) * nW);
    hipMalloc(&dC1, sizeof(uint16_t) * N);
    hipMalloc(&dC2, sizeof(uint16_t) * N);

    int s = 0, kper = 0;
    int rc = q4_gemv_splitk_plan(K, N, &s, &kper);
    if (rc != 0) {
      printf("%7d %6d  plan failed rc=%d\n", N, K, rc);
      continue;
    }
    hipMalloc(&dScratch, sizeof(float) * (size_t)16 * N);

    fill(dA, (size_t)16 * K, 11u);
    fill(dW, nW, 22u);

    Ctx cn{dA, dW, dC1, dScratch, K, N, 0, 1};
    Ctx co{dA, dW, dC2, nullptr, K, N, 1, 1};

    run_once(&cn);
    run_once(&co);
    hipDeviceSynchronize();

    // 5 次重跑逐位一致
    uint16_t* h1 = (uint16_t*)malloc(sizeof(uint16_t) * N);
    uint16_t* h2 = (uint16_t*)malloc(sizeof(uint16_t) * N);
    hipMemcpy(h1, dC1, sizeof(uint16_t) * N, hipMemcpyDeviceToHost);
    int bit = 1;
    for (int r = 0; r < 5; ++r) {
      run_once(&cn);
      hipDeviceSynchronize();
      hipMemcpy(h2, dC1, sizeof(uint16_t) * N, hipMemcpyDeviceToHost);
      if (memcmp(h1, h2, sizeof(uint16_t) * N) != 0) bit = 0;
    }

    // 与旧核对比（fp32 换算后最大相对偏差）
    hipMemcpy(h2, dC2, sizeof(uint16_t) * N, hipMemcpyDeviceToHost);
    double maxden = 1e-30, maxdiff = 0.0;
    for (int j = 0; j < N; ++j) {
      double v1 = bf2f(h1[j]);
      double v2 = bf2f(h2[j]);
      if (fabs(v2) > maxden) maxden = fabs(v2);
      double d = fabs(v1 - v2);
      if (d > maxdiff) maxdiff = d;
    }
    double reldiff = maxdiff / maxden;

    const int iters = (N >= 100000) ? 20 : 200;
    double t_old = time_ms(&co, 5, iters);
    double t_new = time_ms(&cn, 20, iters);
    double bytes = (double)(nW + K + N) * 2.0;

    printf("%7d %6d %2d | %9.1f %8.0f | %9.1f %8.0f | %10.2e %5s\n", N, K, s,
           t_old * 1e3, bytes / (t_old * 1e-3) / 1e9,
           t_new * 1e3, bytes / (t_new * 1e-3) / 1e9,
           reldiff, bit ? "ok" : "DIV");

    // split 扫描
    printf("        split sweep(us):");
    for (int sv = 1; sv <= 8; sv *= 2) {
      struct SArg { const void *A, *W; void* C; void* S; int K, N, s; } sa{
          dA, dW, dC1, dScratch, K, N, sv};
      auto fn = [](void* p) {
        SArg* a = (SArg*)p;
        q4_gemv_bf16_nt_splitk_s(a->A, a->W, a->C, a->S, 1, a->K, a->N, a->s, 0);
      };
      for (int w = 0; w < 20; ++w) fn(&sa);
      hipDeviceSynchronize();
      hipEvent_t e1, e2;
      hipEventCreate(&e1);
      hipEventCreate(&e2);
      hipEventRecord(e1, 0);
      for (int r = 0; r < iters; ++r) fn(&sa);
      hipEventRecord(e2, 0);
      hipEventSynchronize(e2);
      float msv = 0.f;
      hipEventElapsedTime(&msv, e1, e2);
      hipEventDestroy(e1);
      hipEventDestroy(e2);
      printf("  S%d=%.1f", sv, msv / iters * 1e3);
    }
    printf("\n");

    // M 扫描：并发 decode（num_tokens=2/3/4）走的就是这些模板
    printf("        M sweep(us/GBs/reldiff):");
    for (int mv = 1; mv <= 4; mv *= 2) {
      Ctx cm{dA, dW, dC1, dScratch, K, N, 0, mv};
      Ctx c2{dA, dW, dC2, nullptr, K, N, 1, mv};
      run_once(&cm);
      run_once(&c2);
      hipDeviceSynchronize();
      hipMemcpy(h1, dC1, sizeof(uint16_t) * N, hipMemcpyDeviceToHost);
      hipMemcpy(h2, dC2, sizeof(uint16_t) * N, hipMemcpyDeviceToHost);
      double md = 1e-30, mdif = 0.0;
      for (int j = 0; j < N; ++j) {
        double v1 = bf2f(h1[j]), v2 = bf2f(h2[j]);
        if (fabs(v2) > md) md = fabs(v2);
        if (fabs(v1 - v2) > mdif) mdif = fabs(v1 - v2);
      }
      double bm = ((double)mv * K + (double)nW + (double)mv * N) * 2.0;
      double tm = time_ms(&cm, 20, iters);
      printf("  M%d=%.1f/%.0f/%.1e", mv, tm * 1e3, bm / (tm * 1e-3) / 1e9,
             mdif / md);
    }
    printf("\n");

    // M 不变性：同一 A 行在 M=1 与 M=4 下必须逐位相同（并发不等于换结果）
    {
      Ctx c1{dA, dW, dC1, dScratch, K, N, 0, 1};
      Ctx c4{dA, dW, dC1, dScratch, K, N, 0, 4};
      run_once(&c1);
      hipDeviceSynchronize();
      hipMemcpy(h1, dC1, sizeof(uint16_t) * N, hipMemcpyDeviceToHost);
      run_once(&c4);
      hipDeviceSynchronize();
      hipMemcpy(h2, dC1, sizeof(uint16_t) * N, hipMemcpyDeviceToHost);
      const bool m_invariant = memcmp(h1, h2, sizeof(uint16_t) * N) == 0;
      printf("        M-invariance(row0, M1 vs M4): %s\n",
             m_invariant ? "ok" : "DIV");
      m_invariance_failed |= !m_invariant;
    }

    if (bytes <= 40.0 * 1024 * 1024) {
      const int NC = 8;
      uint16_t* dWc[8];
      for (int c = 0; c < NC; ++c) {
        hipMalloc(&dWc[c], sizeof(uint16_t) * nW);
        fill(dWc[c], nW, 100u + c);
      }
      auto rinc = [&](int c) {
        q4_gemv_bf16_nt_splitk_s(dA, dWc[c], dC1, dScratch, 1, K, N, 1, 0);
      };
      for (int w = 0; w < 3; ++w)
        for (int c = 0; c < NC; ++c) rinc(c);
      hipDeviceSynchronize();
      hipEvent_t e1, e2;
      hipEventCreate(&e1);
      hipEventCreate(&e2);
      hipEventRecord(e1, 0);
      for (int r = 0; r < iters; ++r)
        for (int c = 0; c < NC; ++c) rinc(c);
      hipEventRecord(e2, 0);
      hipEventSynchronize(e2);
      float msc = 0.f;
      hipEventElapsedTime(&msc, e1, e2);
      hipEventDestroy(e1);
      hipEventDestroy(e2);
      double usc = msc / (double)(iters * NC) * 1e3;
      printf("        cold-weights(8x, S1): %.1f us  %.0f GB/s\n", usc,
             bytes / (usc * 1e-6) / 1e9);
      for (int c = 0; c < NC; ++c) hipFree(dWc[c]);
    }

    free(h1);
    free(h2);
    hipFree(dA);
    hipFree(dW);
    hipFree(dC1);
    hipFree(dC2);
    hipFree(dScratch);
  }
  return m_invariance_failed ? 1 : 0;
}

