// qsa_tail.hip — persistent QSA output gate + o_proj local partial (TP2: 8 local heads).
#include <hip/hip_runtime.h>
#include <cstdint>
#include <math.h>
#include "mono_runtime.cuh"

namespace q4qsat {
constexpr int NCTA = 240, NTHR = 512, MAXM = 4;
constexpr int NH = 8, HD = 256, QLOCAL = NH * HD, HIDDEN = 2048;

__device__ __forceinline__ float to_f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint16_t from_f(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7F800000u) == 0x7F800000u) {
    uint32_t hi = ((u >> 16) & 0x7FFFu) | ((u >> 31) << 15);
    if ((u & 0x7FFFFFu) != 0u && (hi & 0x7Fu) == 0u) hi |= 1u;
    return (uint16_t)hi;
  }
  return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
  for (int o = 32; o; o >>= 1) v += __shfl_xor(v, o, 64);
  return v;
}
struct Params {
  const uint16_t* attn;   // [M, 8, 256] bf16
  const uint16_t* gate;   // [M, 8, 256] bf16 pre-sigmoid
  const uint16_t* w_o;    // [2048, 2048] row-major (RowParallel local)
  uint16_t* gated;        // [M, 2048] temp bf16
  uint16_t* out;          // [M, 2048] local partial bf16
  int* sync_cnt;
  int* sync_rel;
  int M;
};
__global__ __launch_bounds__(NTHR, 1) void qsa_tail_kernel(Params p) {
  const int cta = blockIdx.x, tid = threadIdx.x;
  const int w64 = tid >> 6, lane64 = tid & 63;
  const int g = cta * NTHR + tid, ng = NCTA * NTHR;
  const int nelem = p.M * QLOCAL;
  for (int idx = g; idx < nelem; idx += ng) {
    const int m = idx / QLOCAL, k = idx - m * QLOCAL;
    const float av = to_f(p.attn[(size_t)m * QLOCAL + k]);
    const float gv = sigmoid(to_f(p.gate[(size_t)m * QLOCAL + k]));
    p.gated[(size_t)m * QLOCAL + k] = from_f(av * gv);
  }
  q4rt::grid_barrier_auto(p.sync_cnt, p.sync_rel, cta, NCTA);
  const int gw = cta * 8 + w64, nw = NCTA * 8;
  const int ntasks = p.M * HIDDEN;
  for (int task = gw; task < ntasks; task += nw) {
    const int m = task / HIDDEN, n = task - m * HIDDEN;
    const uint4* xv = reinterpret_cast<const uint4*>(p.gated + (size_t)m * QLOCAL);
    const uint4* wv = reinterpret_cast<const uint4*>(p.w_o + (size_t)n * QLOCAL);
    float a0 = 0.f, a1 = 0.f;
    for (int i = lane64; i < (QLOCAL >> 3); i += 64) {
      uint4 w4 = wv[i], x4 = xv[i];
      const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w4);
      const uint16_t* xp = reinterpret_cast<const uint16_t*>(&x4);
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        a0 = fmaf(to_f(wp[j]), to_f(xp[j]), a0);
        a1 = fmaf(to_f(wp[j + 1]), to_f(xp[j + 1]), a1);
      }
    }
    float a = wave_sum(a0 + a1);
    if (lane64 == 0) p.out[(size_t)m * HIDDEN + n] = from_f(a);
  }
}
}  // namespace q4qsat

extern "C" int q4_qsa_tail_launch(const void* ps, void* st) {
  q4qsat::Params p = *reinterpret_cast<const q4qsat::Params*>(ps);
  if (p.M < 1 || p.M > q4qsat::MAXM) return -4;
  q4qsat::qsa_tail_kernel<<<q4qsat::NCTA, q4qsat::NTHR, 0, (hipStream_t)st>>>(p);
  return (int)hipGetLastError();
}
