// Qwen4 融合类算子微基准（gfx906 / FP16）
// 覆盖：MoE Router 全链（gate dot + top-8 + 排序 + 归一）、
//       HC/GemmaRMSNorm + SiLU + gate mix 融合、Graph 捕获/重放链路
// 真实规格：num_experts=256, hidden=2048, top_k=8, hc_width=8192
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>

#define CK(x) do { hipError_t _e=(x); if(_e!=hipSuccess){ \
  printf("{\"error\":\"%s\",\"msg\":\"%s\"}\n", #x, hipGetErrorString(_e)); exit(1);} } while(0)

static double median(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size()/2];
}

// ---------------- MoE Router ----------------
__device__ void top8_from(const float* v, int n, int* ids, float* wts) {
  for (int k = 0; k < 8; ++k) {
    int bi = -1; float bv = -1e30f;
    for (int i = 0; i < n; ++i) {
      bool used = false;
      for (int j = 0; j < k; ++j) if (ids[j] == i) { used = true; break; }
      if (!used && v[i] > bv) { bv = v[i]; bi = i; }
    }
    ids[k] = bi; wts[k] = bv;
  }
  // 按 expert id 升序（grouped GEMM 需要），同时保持权重配对
  for (int i = 1; i < 8; ++i) {
    int id = ids[i]; float w = wts[i]; int j = i - 1;
    while (j >= 0 && ids[j] > id) { ids[j+1] = ids[j]; wts[j+1] = wts[j]; --j; }
    ids[j+1] = id; wts[j+1] = w;
  }
  float s = 0.f;
  for (int k = 0; k < 8; ++k) s += wts[k];
  for (int k = 0; k < 8; ++k) wts[k] /= (s + 1e-20f);
}

// 融合：1 CTA = 256 experts，一次 launch 出 ids/weights
__global__ void router_fused(const __half* __restrict__ W, const __half* __restrict__ x,
                             int* __restrict__ ids, float* __restrict__ wts, int E, int K) {
  extern __shared__ float lg[];
  const int e = threadIdx.x;
  float acc = 0.f;
  if (e < E) {
    const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)e * K);
    const uint4* xr = reinterpret_cast<const uint4*>(x);
    const int nvec = K >> 3;
    for (int i = 0; i < nvec; ++i) {
      uint4 w = wr[i], xv = xr[i];
      const __half2* wh = reinterpret_cast<const __half2*>(&w);
      const __half2* xh = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 wf = __half22float2(wh[j]);
        float2 xf = __half22float2(xh[j]);
        acc += wf.x*xf.x + wf.y*xf.y;
      }
    }
    lg[e] = acc;
  }
  __syncthreads();
  if (e == 0) top8_from(lg, E, ids, wts);
}

// 分段：dot kernel + topk kernel + norm kernel（模拟生产三次 launch）
__global__ void router_dot(const __half* __restrict__ W, const __half* __restrict__ x,
                           float* __restrict__ logits, int E, int K) {
  // 每 CTA 一个 expert 行, 256 线程协作读该行 (合并访存)
  const int e = blockIdx.x;
  if (e >= E) return;
  const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)e * K);
  const uint4* xr = reinterpret_cast<const uint4*>(x);
  float acc = 0.f;
  const int nvec = K >> 3;
  for (int i = threadIdx.x; i < nvec; i += blockDim.x) {
    uint4 w = wr[i], xv = xr[i];
    const __half2* wh = reinterpret_cast<const __half2*>(&w);
    const __half2* xh = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 wf = __half22float2(wh[j]);
      float2 xf = __half22float2(xh[j]);
      acc += wf.x*xf.x + wf.y*xf.y;
    }
  }
  __shared__ float red[8];
  __shared__ float s2[32];
  const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
  if (lane == 0) s2[wp] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.f;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) t += s2[w];
    logits[e] = t;
  }
}
__global__ void router_topk(const float* __restrict__ logits, int* __restrict__ ids,
                            float* __restrict__ wts, int E) {
  extern __shared__ float lg[];
  for (int i = threadIdx.x; i < E; i += blockDim.x) lg[i] = logits[i];
  __syncthreads();
  if (threadIdx.x == 0) top8_from(lg, E, ids, wts);
}

// ---------------- HC / GemmaRMSNorm + SiLU + gate ----------------
// 分段: rmsnorm -> n; silu -> s; combine -> y
__global__ void rmsnorm_only(const __half* __restrict__ x, const __half* __restrict__ w,
                             float* __restrict__ n, int D, float eps) {
  __shared__ float red[32];
  const int t = threadIdx.x;
  float ss = 0.f;
  for (int i = t; i < D; i += blockDim.x) { float v = __half2float(x[i]); ss += v*v; }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down(ss, off, 32);
  if ((t & 31) == 0) red[t >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
  for (int wgi = 0; wgi < (int)(blockDim.x >> 5); ++wgi) tot += red[wgi];
  const float rstd = rsqrtf(tot / D + eps);
  for (int i = t; i < D; i += blockDim.x)
    n[i] = __half2float(x[i]) * rstd * (1.f + __half2float(w[i]));
}
__global__ void silu_only(const __half* __restrict__ z, float* __restrict__ s, int D) {
  for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < D; i += gridDim.x*blockDim.x) {
    float v = __half2float(z[i]);
    s[i] = v / (1.f + expf(-v));
  }
}
__global__ void combine_only(const float* __restrict__ n, const float* __restrict__ s,
                             const __half* __restrict__ g, __half* __restrict__ y, int D) {
  for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < D; i += gridDim.x*blockDim.x)
    y[i] = __float2half(n[i] * s[i] * __half2float(g[i]));
}
// 融合: 1 CTA 一次读完 x/z/w/g，只写 y
__global__ void hc_fused(const __half* __restrict__ x, const __half* __restrict__ z,
                         const __half* __restrict__ w, const __half* __restrict__ g,
                         __half* __restrict__ y, int D, float eps) {
  extern __shared__ __half lx[];   // 缓存 x, 避免第二遍 HBM 读
  __shared__ float red[32];
  const int t = threadIdx.x;
  float ss = 0.f;
  for (int i = t; i < D; i += blockDim.x) { float v = __half2float(x[i]); lx[i] = x[i]; ss += v*v; }
  __syncthreads();
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down(ss, off, 32);
  if ((t & 31) == 0) red[t >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
  for (int wgi = 0; wgi < (int)(blockDim.x >> 5); ++wgi) tot += red[wgi];
  const float rstd = rsqrtf(tot / D + eps);
  for (int i = t; i < D; i += blockDim.x) {
    const float nv = __half2float(lx[i]) * rstd * (1.f + __half2float(w[i]));
    const float zv = __half2float(z[i]);
    const float sv = zv / (1.f + expf(-zv));
    y[i] = __float2half(nv * sv * __half2float(g[i]));
  }
}

int main(int argc, char** argv) {
  int dev = (argc > 1 && argv[1][0] != '-') ? atoi(argv[1]) : 0;
  CK(hipSetDevice(dev));
  hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, dev));

  // ---------- router ----------
  {
    const int E = 256, K = 2048;
    std::vector<__half> hW((size_t)E*K), hx(K);
    srand(41);
    for (auto& z : hW) z = __float2half((rand()%200-100)/300.0f);
    for (auto& z : hx) z = __float2half((rand()%200-100)/300.0f);
    __half *dW, *dx; int* dids; float* dwts; float* dlog;
    CK(hipMalloc(&dW, hW.size()*2)); CK(hipMalloc(&dx, K*2));
    CK(hipMalloc(&dids, 8*4)); CK(hipMalloc(&dwts, 8*4)); CK(hipMalloc(&dlog, E*4));
    CK(hipMemcpy(dW, hW.data(), hW.size()*2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dx, hx.data(), K*2, hipMemcpyHostToDevice));
    int hids1[8], hids2[8]; float hw1[8], hw2[8];
    auto fused = [&]() { router_fused<<<1, 256, E*sizeof(float)>>>(dW, dx, dids, dwts, E, K); };
    auto split3 = [&]() {
      router_dot<<<E, 256>>>(dW, dx, dlog, E, K);
      router_topk<<<1, 256, E*sizeof(float)>>>(dlog, dids, dwts, E);
    };
    fused(); CK(hipDeviceSynchronize());
    CK(hipMemcpy(hids1, dids, 32, hipMemcpyDeviceToHost));
    CK(hipMemcpy(hw1, dwts, 32, hipMemcpyDeviceToHost));
    split3(); CK(hipDeviceSynchronize());
    CK(hipMemcpy(hids2, dids, 32, hipMemcpyDeviceToHost));
    CK(hipMemcpy(hw2, dwts, 32, hipMemcpyDeviceToHost));
    double mx = 0;
    for (int i = 0; i < 8; ++i) mx = std::max(mx, fabs((double)hw1[i]-hw2[i]));
    int idmismatch = 0;
    for (int i = 0; i < 8; ++i) if (hids1[i] != hids2[i]) ++idmismatch;
    auto bench = [&](bool useFused) -> double {
      auto run = [&]() { if (useFused) fused(); else split3(); };
      for (int i = 0; i < 10; ++i) run();
      CK(hipDeviceSynchronize());
      hipEvent_t a,b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
      std::vector<double> ts;
      for (int r = 0; r < 9; ++r) {
        CK(hipEventRecord(a));
        for (int i = 0; i < 20; ++i) run();
        CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
        float ms=0; CK(hipEventElapsedTime(&ms,a,b)); ts.push_back(ms/20.0);
      }
      CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
      return median(ts);
    };
    double mf = bench(true), ms2 = bench(false);
    printf("{\"op\":\"moe_router\",\"E\":%d,\"K\":%d,\"topk\":8,\"impl\":\"fused_1launch\",\"ms\":%.4f,\"gbps\":%.2f,\"maxAbsErr\":%.3e,\"idMismatch\":%d}\n",
           E,K,mf,(double)E*K*2/1e9/(mf*1e-3),mx,idmismatch);
    printf("{\"op\":\"moe_router\",\"E\":%d,\"K\":%d,\"topk\":8,\"impl\":\"split_2launch\",\"ms\":%.4f,\"gbps\":%.2f,\"maxAbsErr\":%.3e,\"idMismatch\":%d}\n",
           E,K,ms2,(double)E*K*2/1e9/(ms2*1e-3),mx,idmismatch);
  }

  // ---------- HC / RMSNorm ----------
  {
    const int D = 8192;
    std::vector<__half> hx(D), hz(D), hw(D), hg(D);
    srand(43);
    for (auto& z : hx) z = __float2half((rand()%200-100)/200.0f);
    for (auto& z : hz) z = __float2half((rand()%200-100)/200.0f);
    for (auto& z : hw) z = __float2half((rand()%100)/300.0f);
    for (auto& z : hg) z = __float2half((rand()%100)/100.0f);
    std::vector<__half> y1(D), y2(D);
    __half *dx, *dz, *dw, *dg, *dy; float *dn, *ds;
    CK(hipMalloc(&dx, D*2)); CK(hipMalloc(&dz, D*2)); CK(hipMalloc(&dw, D*2)); CK(hipMalloc(&dg, D*2));
    CK(hipMalloc(&dy, D*2)); CK(hipMalloc(&dn, D*4)); CK(hipMalloc(&ds, D*4));
    CK(hipMemcpy(dx, hx.data(), D*2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dz, hz.data(), D*2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dw, hw.data(), D*2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dg, hg.data(), D*2, hipMemcpyHostToDevice));
    auto fused = [&]() { hc_fused<<<1, 256, D*sizeof(__half)>>>(dx, dz, dw, dg, dy, D, 1e-6f); };
    auto split3 = [&]() {
      rmsnorm_only<<<1, 256>>>(dx, dw, dn, D, 1e-6f);
      silu_only<<<(D+255)/256, 256>>>(dz, ds, D);
      combine_only<<<(D+255)/256, 256>>>(dn, ds, dg, dy, D);
    };
    fused(); CK(hipDeviceSynchronize());
    CK(hipMemcpy(y1.data(), dy, D*2, hipMemcpyDeviceToHost));
    split3(); CK(hipDeviceSynchronize());
    CK(hipMemcpy(y2.data(), dy, D*2, hipMemcpyDeviceToHost));
    double mx = 0;
    for (int i = 0; i < D; ++i) mx = std::max(mx, fabs((double)__half2float(y1[i])-__half2float(y2[i])));
    auto bench = [&](bool useFused) -> double {
      auto run = [&]() { if (useFused) fused(); else split3(); };
      for (int i = 0; i < 20; ++i) run();
      CK(hipDeviceSynchronize());
      hipEvent_t a,b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
      std::vector<double> ts;
      for (int r = 0; r < 9; ++r) {
        CK(hipEventRecord(a));
        for (int i = 0; i < 50; ++i) run();
        CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
        float ms=0; CK(hipEventElapsedTime(&ms,a,b)); ts.push_back(ms/50.0);
      }
      CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
      return median(ts);
    };
    double mf = bench(true), ms2 = bench(false);
    double bytes = (double)D*2*5;   // 4 读 + 1 写
    printf("{\"op\":\"hc_rmsnorm_silu\",\"D\":%d,\"impl\":\"fused_1launch\",\"ms\":%.4f,\"gbps\":%.2f,\"maxAbsErr\":%.3e}\n", D, mf, bytes/1e9/(mf*1e-3), mx);
    printf("{\"op\":\"hc_rmsnorm_silu\",\"D\":%d,\"impl\":\"split_3launch\",\"ms\":%.4f,\"gbps\":%.2f,\"maxAbsErr\":%.3e}\n", D, ms2, bytes/1e9/(ms2*1e-3), mx);
  }

  // ---------- Graph: 8 个小算子链, 逐 launch vs graph replay ----------
  {
    const int D = 8192;
    std::vector<__half> hx(D), hz(D), hw(D), hg(D);
    for (auto& z : hx) z = __float2half(0.01f);
    for (auto& z : hz) z = __float2half(0.02f);
    for (auto& z : hw) z = __float2half(0.03f);
    for (auto& z : hg) z = __float2half(0.5f);
    __half *dx, *dz, *dw, *dg, *dy; float *dn, *ds;
    CK(hipMalloc(&dx, D*2)); CK(hipMalloc(&dz, D*2)); CK(hipMalloc(&dw, D*2)); CK(hipMalloc(&dg, D*2));
    CK(hipMalloc(&dy, D*2)); CK(hipMalloc(&dn, D*4)); CK(hipMalloc(&ds, D*4));
    CK(hipMemcpy(dx, hx.data(), D*2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dz, hz.data(), D*2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dw, hw.data(), D*2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dg, hg.data(), D*2, hipMemcpyHostToDevice));
    auto launch_chain = [&](hipStream_t st) {
      for (int r = 0; r < 4; ++r) {
        hc_fused<<<1, 256, D*sizeof(__half), st>>>(dx, dz, dw, dg, dy, D, 1e-6f);
        silu_only<<<(D+255)/256, 256, 0, st>>>(dy, ds, D);
      }
    };
    // 逐 launch
    for (int i = 0; i < 10; ++i) launch_chain(0);
    CK(hipDeviceSynchronize());
    hipEvent_t a,b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    std::vector<double> t1, t2;
    for (int r = 0; r < 9; ++r) {
      CK(hipEventRecord(a));
      for (int i = 0; i < 20; ++i) launch_chain(0);
      CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
      float ms=0; CK(hipEventElapsedTime(&ms,a,b)); t1.push_back(ms/20.0);
    }
    // graph capture
    hipStream_t cs; CK(hipStreamCreate(&cs));
    CK(hipStreamBeginCapture(cs, hipStreamCaptureModeGlobal));
    launch_chain(cs);
    hipGraph_t g; CK(hipStreamEndCapture(cs, &g));
    hipGraphExec_t ge; CK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    for (int i = 0; i < 10; ++i) CK(hipGraphLaunch(ge, 0));
    CK(hipDeviceSynchronize());
    for (int r = 0; r < 9; ++r) {
      CK(hipEventRecord(a));
      for (int i = 0; i < 20; ++i) CK(hipGraphLaunch(ge, 0));
      CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
      float ms=0; CK(hipEventElapsedTime(&ms,a,b)); t2.push_back(ms/20.0);
    }
    double m1 = median(t1), m2 = median(t2);
    size_t nnodes = 0; CK(hipGraphGetNodes(g, nullptr, &nnodes));
    printf("{\"op\":\"graph_chain8\",\"nodes\":%zu,\"impl\":\"per_launch\",\"ms\":%.4f}\n", nnodes, m1);
    printf("{\"op\":\"graph_chain8\",\"nodes\":%zu,\"impl\":\"graph_replay\",\"ms\":%.4f,\"speedup\":%.3f}\n", nnodes, m2, m1/m2);
  }

  printf("{\"status\":\"done\",\"arch\":\"%s\",\"cu\":%d}\n", prop.gcnArchName, prop.multiProcessorCount);
  return 0;
}
