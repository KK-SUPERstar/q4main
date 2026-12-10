// gfx906 expert-weight transfer pipeline: serial vs 2-stream overlapped, real Qwen4 expert size.
// One expert = [2048, 2048] fp16 = 8 MiB. 8 experts per MoE layer (top-8, M=1).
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

int main(int argc, char** argv) {
  int dev = (argc > 1) ? atoi(argv[1]) : 0;
  CK(hipSetDevice(dev));

  const int E = 8, N = 2048, K = 2048;
  const size_t esz = (size_t)N * K * sizeof(__half);   // 8 MiB per expert
  const size_t total = E * esz;                        // 64 MiB

  // pinned host staging (one buffer per expert, as a real slot cache would)
  std::vector<void*> h(E);
  for (int e = 0; e < E; ++e) {
    CK(hipHostMalloc(&h[e], esz, hipHostMallocDefault));
    memset(h[e], 0x11, esz);
  }
  __half* dSlot = nullptr;
  __half* dX = nullptr;
  float* dY = nullptr;
  CK(hipMalloc(&dSlot, total));
  CK(hipMalloc(&dX, (size_t)K * sizeof(__half)));
  CK(hipMalloc(&dY, (size_t)N * sizeof(float)));
  CK(hipMemset(dX, 0, (size_t)K * sizeof(__half)));

  hipStream_t s0, s1;
  CK(hipStreamCreate(&s0));
  CK(hipStreamCreate(&s1));
  hipEvent_t e0, e1;
  CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));

  std::vector<hipEvent_t> ev(E);
  for (int i = 0; i < E; ++i) CK(hipEventCreateWithFlags(&ev[i], hipEventDisableTiming));

  // ---- 1. copy only, serial, single stream ----
  std::vector<double> tCopyAll;
  for (int r = 0; r < 9; ++r) {
    CK(hipEventRecord(e0, s0));
    for (int e = 0; e < E; ++e)
      CK(hipMemcpyAsync(dSlot + (size_t)e * N * K, h[e], esz, hipMemcpyHostToDevice, s0));
    CK(hipEventRecord(e1, s0)); CK(hipEventSynchronize(e1));
    float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
    tCopyAll.push_back(ms);
  }
  double t_copy = median(tCopyAll);

  // ---- 2. compute only (weights already resident) ----
  std::vector<double> tCompAll;
  for (int r = 0; r < 9; ++r) {
    CK(hipEventRecord(e0, s1));
    for (int e = 0; e < E; ++e)
      gemv_m1<<<N, 256, 0, s1>>>(dSlot + (size_t)e * N * K, dX, dY, K);
    CK(hipEventRecord(e1, s1)); CK(hipEventSynchronize(e1));
    float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
    tCompAll.push_back(ms);
  }
  double t_comp = median(tCompAll);

  // ---- 3. serial copy -> compute (no overlap) ----
  std::vector<double> tSerial;
  for (int r = 0; r < 9; ++r) {
    CK(hipEventRecord(e0, s0));
    for (int e = 0; e < E; ++e)
      CK(hipMemcpyAsync(dSlot + (size_t)e * N * K, h[e], esz, hipMemcpyHostToDevice, s0));
    for (int e = 0; e < E; ++e)
      gemv_m1<<<N, 256, 0, s0>>>(dSlot + (size_t)e * N * K, dX, dY, K);
    CK(hipEventRecord(e1, s0)); CK(hipEventSynchronize(e1));
    float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
    tSerial.push_back(ms);
  }
  double t_serial = median(tSerial);

  // ---- 4. pipelined: copy on s0, compute on s1, per-expert event dependency ----
  std::vector<double> tPipe;
  for (int r = 0; r < 9; ++r) {
    CK(hipEventRecord(e0, s0));
    for (int e = 0; e < E; ++e) {
      CK(hipMemcpyAsync(dSlot + (size_t)e * N * K, h[e], esz, hipMemcpyHostToDevice, s0));
      CK(hipEventRecord(ev[e], s0));
    }
    for (int e = 0; e < E; ++e) {
      CK(hipStreamWaitEvent(s1, ev[e], 0));
      gemv_m1<<<N, 256, 0, s1>>>(dSlot + (size_t)e * N * K, dX, dY, K);
    }
    CK(hipEventRecord(e1, s1)); CK(hipEventSynchronize(e1));
    float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
    tPipe.push_back(ms);
  }
  double t_pipe = median(tPipe);

  // ---- 5. single-expert latency vs size ----
  struct Row { double mib, ms, gbps, us; };
  std::vector<Row> rows;
  const size_t sizes[] = {1u<<20, 2u<<20, 4u<<20, 8u<<20};
  for (size_t si = 0; si < 4; ++si) {
    size_t sz = sizes[si];
    std::vector<double> ts;
    for (int r = 0; r < 15; ++r) {
      CK(hipEventRecord(e0, s0));
      CK(hipMemcpyAsync(dSlot, h[0], sz, hipMemcpyHostToDevice, s0));
      CK(hipEventRecord(e1, s0)); CK(hipEventSynchronize(e1));
      float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
      ts.push_back(ms);
    }
    double ms = median(ts);
    printf("{\"bench\":\"single_expert_h2d\",\"mib\":%.0f,\"ms\":%.4f,\"us\":%.1f,\"gbps\":%.2f}\n",
           sz / 1048576.0, ms, ms * 1000.0, sz / (ms * 1e6));
  }

  printf("{\"bench\":\"copy_only\",\"experts\":%d,\"mib\":%.0f,\"ms\":%.3f,\"gbps\":%.2f}\n",
         E, total / 1048576.0, t_copy, total / (t_copy * 1e6));
  printf("{\"bench\":\"compute_only\",\"experts\":%d,\"ms\":%.3f,\"usPerExpert\":%.1f}\n",
         E, t_comp, t_comp * 1000.0 / E);
  printf("{\"bench\":\"serial_copy_then_compute\",\"ms\":%.3f,\"usPerExpert\":%.1f}\n",
         t_serial, t_serial * 1000.0 / E);
  printf("{\"bench\":\"pipelined_2stream\",\"ms\":%.3f,\"usPerExpert\":%.1f,\"overlapGainPct\":%.1f}\n",
         t_pipe, t_pipe * 1000.0 / E, 100.0 * (t_serial - t_pipe) / t_serial);
  printf("{\"check\":\"pipeline_vs_serial\",\"copyMs\":%.3f,\"computeMs\":%.3f,\"serialMs\":%.3f,"
         "\"sumParts\":%.3f,\"efficiency\":%.3f}\n",
         t_copy, t_comp, t_serial, t_copy + t_comp, (t_copy + t_comp) / t_serial);

  (void)rows;
  for (int e = 0; e < E; ++e) CK(hipHostFree(h[e]));
  CK(hipFree(dSlot)); CK(hipFree(dX)); CK(hipFree(dY));
  printf("{\"status\":\"done\"}\n");
  return 0;
}
