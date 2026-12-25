#include <hip/hip_runtime.h>
#include <math.h>
__device__ __forceinline__ float dpp_sum64(float v, int lane) {
#pragma unroll
  for (int d = 8; d >= 1; d >>= 1) {
    const int sl = (lane >= d) ? (lane - d) : 0;
    const float sv = __shfl(v, sl, 64);       // all lanes must execute shfl
    v = (lane >= d) ? (sv + v) : v;
  }
  const int row = lane >> 4;
  // All lanes must execute shfl (wave-wide collective); select odd rows after.
  const int src = (row & 1) ? ((row - 1) * 16 + 15) : 15;
  float rbnb = __shfl(v, src, 64);
  if (row & 1) v = rbnb + v;
  float nb = __shfl(v, 31, 64);
  v = nb + v;
  return v;
}
__global__ void probe_k(const float* logits, float* out_sum, float* out_e, float* out_max, int M) {
  int row = blockIdx.x; int lane = threadIdx.x;
  const float* lg = logits + row * 256;
  float p[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) p[j] = lg[lane * 4 + j];
  float m = fmaxf(fmaxf(p[0], p[1]), p[2]); m = fmaxf(m, p[3]);
  float mm = m;
  mm = fmaxf(mm, __shfl_xor(mm, 1, 64));
  mm = fmaxf(mm, __shfl_xor(mm, 2, 64));
  mm = fmaxf(mm, __shfl_xor(mm, 4, 64));
  mm = fmaxf(mm, __shfl_xor(mm, 8, 64));
  mm = fmaxf(mm, __shfl_xor(mm, 16, 64));
  mm = fmaxf(mm, __shfl_xor(mm, 32, 64));
  float e[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) e[j] = exp2f((p[j] - mm) * 1.4426950408889634f);
  float es = ((e[0] + e[1]) + e[2]) + e[3];
  float sum = dpp_sum64(es, lane);
  sum = __shfl(sum, 63, 64);
  if (lane == 0) { out_sum[row] = sum; out_max[row] = mm; }
#pragma unroll
  for (int j = 0; j < 4; ++j) out_e[row * 256 + lane * 4 + j] = e[j];
}
extern "C" void probe_topk(const float* logits, float* out_sum, float* out_e, float* out_max, int M) {
  probe_k<<<M, 64>>>(logits, out_sum, out_e, out_max, M);
}
