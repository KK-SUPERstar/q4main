// Qwen4 QSA 算子微基准（gfx906 / FP16）
// 语义对齐生产实现 vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py 与 ops/qsa.py：
//   indexer : logits[t][b] = sum_{d<H*D} q[t][d] * k[b][d]        (H=4, D=128)
//   sparse  : o[t][h] = softmax(q[t][h] . k[i] * scale) 加权求和 v[i], i in top-k
// 真实规格：indexer_n_heads=4, indexer_head_dim=128, budget=2048, compress_ratio=4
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

// ---------- indexer score ----------
// v1: 一个 warp 一个 block, 32 线程分摊 512 维
__global__ void idx_score_v1(const __half* __restrict__ q, const __half* __restrict__ k,
                             float* __restrict__ logits, int T, int B, int DIM) {
  const int b = blockIdx.x;
  const int t = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const uint4* kb = reinterpret_cast<const uint4*>(k + (size_t)b * DIM);
  const uint4* qb = reinterpret_cast<const uint4*>(q + (size_t)t * DIM);
  const int nvec = DIM >> 3;
  float acc = 0.f;
  for (int i = lane; i < nvec; i += 32) {
    uint4 kv = kb[i], qv = qb[i];
    const __half2* kh = reinterpret_cast<const __half2*>(&kv);
    const __half2* qh = reinterpret_cast<const __half2*>(&qv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 kf = __half22float2(kh[j]);
      float2 qf = __half22float2(qh[j]);
      acc += kf.x*qf.x + kf.y*qf.y;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
  if (lane == 0) logits[(size_t)t * B + b] = acc;
}

// v2: 一个 CTA 处理 4 个 block, q 常驻 LDS, 256 线程
__global__ void idx_score_v2(const __half* __restrict__ q, const __half* __restrict__ k,
                             float* __restrict__ logits, int T, int B, int DIM) {
  extern __shared__ __half lq[];
  const int t = blockIdx.y;
  const int b0 = blockIdx.x * 4;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (int i = tid; i < DIM; i += blockDim.x) lq[i] = q[(size_t)t * DIM + i];
  __syncthreads();
  const int nvec = DIM >> 3;
  // 0..3 号 warp 各负责一个 block; 4..7 号 warp 分担 3 号之后的余量(若 B 不足则跳过)
  const int sub = warp & 3;
  const int part = warp >> 2;          // 0 或 1, 同一 block 的第二个 warp
  const int b = b0 + sub;
  if (b >= B) return;
  const uint4* kb = reinterpret_cast<const uint4*>(k + (size_t)b * DIM);
  const uint4* qb = reinterpret_cast<const uint4*>(lq);
  float acc = 0.f;
  for (int i = lane + part * 32; i < nvec; i += 64) {
    uint4 kv = kb[i], qv = qb[i];
    const __half2* kh = reinterpret_cast<const __half2*>(&kv);
    const __half2* qh = reinterpret_cast<const __half2*>(&qv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 kf = __half22float2(kh[j]);
      float2 qf = __half22float2(qh[j]);
      acc += kf.x*qf.x + kf.y*qf.y;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
  __shared__ float red[8];
  if (lane == 0) red[warp] = acc;
  __syncthreads();
  if (tid == 0) logits[(size_t)t * B + b0 + sub] = red[sub] + red[sub + 4];
}

// NOTE (wave audit 2026-12-09): three attn kernels used to live here. They
// assumed 32-lane warps and called __shfl_sync(0xffffffff) after an early
// return; on gfx906 (wave64) that retired half a wavefront and faulted the
// queue with HSA_STATUS_ERROR_EXCEPTION. Deleted rather than #if 0 - the
// working replacement is qsa/attn64.hip (v3 wave-agnostic, v4 split-K4).
// The indexer kernels above are unaffected: their reductions are __shfl_down
// with an explicit width of 32.

static float ref_dot(const std::vector<__half>& a, size_t ao, const std::vector<__half>& b, size_t bo, int D) {
  double s = 0;
  for (int i = 0; i < D; ++i) s += (double)__half2float(a[ao+i]) * __half2float(b[bo+i]);
  return (float)s;
}

int main(int argc, char** argv) {
  int dev = (argc > 1 && argv[1][0] != '-') ? atoi(argv[1]) : 0;
  int pressure = (argc > 2 && !strcmp(argv[2], "pressure"));
  CK(hipSetDevice(dev));
  hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, dev));
  const size_t PB = (size_t)512 << 20;
  float* dpress = nullptr;
  if (pressure) { CK(hipMalloc(&dpress, PB)); CK(hipMemset(dpress, 0, PB)); }

  // ---------- indexer ----------
  const int H = 4, HD = 128, DIM = H * HD;   // 512
  const int Ts[] = {1, 32};
  const int Bs[] = {512, 1024, 4096, 8192};
  for (int ti = 0; ti < 2; ++ti) {
    for (int bi = 0; bi < 4; ++bi) {
      const int T = Ts[ti], B = Bs[bi];
      std::vector<__half> hq((size_t)T*DIM), hk((size_t)B*DIM);
      std::vector<float> ref((size_t)T*B), got((size_t)T*B);
      srand(23);
      for (auto& z : hq) z = __float2half((rand()%200-100)/300.0f);
      for (auto& z : hk) z = __float2half((rand()%200-100)/300.0f);
      for (int t = 0; t < T; ++t)
        for (int b = 0; b < B; ++b) ref[(size_t)t*B+b] = ref_dot(hq, (size_t)t*DIM, hk, (size_t)b*DIM, DIM);
      __half *dq, *dk; float* dl;
      CK(hipMalloc(&dq, hq.size()*2)); CK(hipMalloc(&dk, hk.size()*2)); CK(hipMalloc(&dl, (size_t)T*B*4));
      CK(hipMemcpy(dq, hq.data(), hq.size()*2, hipMemcpyHostToDevice));
      CK(hipMemcpy(dk, hk.data(), hk.size()*2, hipMemcpyHostToDevice));
      for (int impl = 1; impl <= (argc > 3 && !strcmp(argv[3], "nosplit") ? 1 : 2); ++impl) {
        auto run = [&]() {
          if (impl == 1) idx_score_v1<<<dim3(B, T), 32>>>(dq, dk, dl, T, B, DIM);
          else idx_score_v2<<<dim3((B+3)/4, T), 256, DIM*sizeof(__half)>>>(dq, dk, dl, T, B, DIM);
        };
        run(); CK(hipDeviceSynchronize());
        CK(hipMemcpy(got.data(), dl, (size_t)T*B*4, hipMemcpyDeviceToHost));
        double mx = 0; for (size_t i = 0; i < got.size(); ++i) mx = std::max(mx, fabs((double)got[i]-ref[i]));
        for (int i = 0; i < 10; ++i) run(); CK(hipDeviceSynchronize());
        hipEvent_t a,b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
        std::vector<double> ts;
        for (int r = 0; r < 9; ++r) {
          if (pressure) CK(hipMemset(dpress, 0, PB));
          CK(hipEventRecord(a));
          for (int i = 0; i < 20; ++i) run();
          CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
          float ms=0; CK(hipEventElapsedTime(&ms,a,b)); ts.push_back(ms/20.0);
        }
        double ms = median(ts);
        double bytes = ((double)B*DIM*2 + (double)T*DIM*2 + (double)T*B*4);
        printf("{\"op\":\"qsa_indexer_score\",\"T\":%d,\"B\":%d,\"DIM\":%d,\"impl\":\"%s\",\"ms\":%.4f,\"gbps\":%.2f,\"gflops\":%.2f,\"maxAbsErr\":%.3e,\"pressure\":%d}\n",
               T,B,DIM, impl==1?"v1_warp_per_block":"v2_four_blocks_cta", ms, bytes/1e9/(ms*1e-3),
               (double)T*B*DIM*2/(ms*1e-3)/1e9, mx, pressure);
        CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
      }
      CK(hipFree(dq)); CK(hipFree(dk)); CK(hipFree(dl));
    }
  }

  // sparse attention moved to qsa/attn64.hip
  printf("{\"status\":\"done\",\"arch\":\"%s\",\"cu\":%d}\n", prop.gcnArchName, prop.multiProcessorCount);
  return 0;
}
