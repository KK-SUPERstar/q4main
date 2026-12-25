// Fast HC up+gate_mix kernel for decode M<=16, gfx936.
// W is [K=256, HC*HC_DIM] bf16 contiguous (transposed weight), L is [M,256] (row stride ldL),
// X is [M, HC*HC_DIM], OUT [M, HC_DIM]. One warp computes one output column j for one token:
// reads 4 rows of W (s=0..3) with coalesced uint4 (lane covers 8 k-values), dot with L,
// sigmoid * X mean over HC. Exposes q4_hc_up_gate_mix{,_strided} ABI v2 compatible symbols.
#include <hip/hip_runtime.h>
#include <cstdint>
namespace q4hcf {
__device__ __forceinline__ float to_f(uint16_t b){ return __uint_as_float((uint32_t)b<<16); }
template<int HC, int HD, bool APPLY_SILU>
__global__ __launch_bounds__(256,4) void up_gate_mix_warp(
    const uint16_t* __restrict__ L, int ldL,
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    uint16_t* __restrict__ OUT, int M) {
  constexpr int K = 256;
  const int lane = threadIdx.x & 31;
  const int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
  const int j = warp;
  const int m = blockIdx.y;
  if (j >= HD || m >= M) return;
  const uint16_t* lrow = L + (size_t)m * ldL;
  uint4 lv = reinterpret_cast<const uint4*>(lrow + lane * 8)[0];
  const uint16_t* lp = reinterpret_cast<const uint16_t*>(&lv);
  float lf[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float v = to_f(lp[i]);
    if (APPLY_SILU) {
      // reference: hc_silu outputs bf16 before the up projection
      float x = v * (1.f / (float)HC);
      v = x / (1.f + __expf(-x));
      uint32_t u = __float_as_uint(v);
      v = __uint_as_float(((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16) << 16);
    }
    lf[i] = v;
  }
  float sum = 0.f;
  const uint16_t* xrow = X + (size_t)m * (HC * HD);
#pragma unroll
  for (int s = 0; s < HC; ++s) {
    const uint16_t* wrow = W + (size_t)(s * HD + j) * K;
    uint4 wv = reinterpret_cast<const uint4*>(wrow + lane * 8)[0];
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      a0 = fmaf(lf[i], to_f(wp[i]), a0);
      a1 = fmaf(lf[i + 1], to_f(wp[i + 1]), a1);
    }
    float a = a0 + a1;
#pragma unroll
    for (int d = 16; d; d >>= 1) a += __shfl_down(a, d, 32);
    a = __shfl(a, 0, 32);
    float g = 1.f / (1.f + __expf(-a));
    sum += g * to_f(xrow[s * HD + j]);
  }
  if (lane == 0) {
    float o = sum * (1.f / (float)HC);
    uint32_t u = __float_as_uint(o);
    uint16_t h = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    OUT[(size_t)m * HD + j] = h;
  }
}

template<int HC, int HD>
__global__ __launch_bounds__(256,4) void up_gate_mix_warp_silu(
    const uint16_t* __restrict__ L, int ldL,
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    uint16_t* __restrict__ OUT, int M) {
  constexpr int K = 256;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int j = blockIdx.x * 8 + warp;
  const int m = blockIdx.y;
  if (m >= M) return;
  __shared__ float sl[256];
  const uint16_t* lrow = L + (size_t)m * ldL;
  {
    float v = to_f(lrow[threadIdx.x]);
    const float x = v * (1.f / (float)HC);
    v = x / (1.f + __expf(-x));
    uint32_t u = __float_as_uint(v);
    sl[threadIdx.x] = __uint_as_float(((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16) << 16);
  }
  __syncthreads();
  if (j >= HD) return;
  float lf[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) lf[i] = sl[lane * 8 + i];
  float sum = 0.f;
  const uint16_t* xrow = X + (size_t)m * (HC * HD);
#pragma unroll
  for (int s = 0; s < HC; ++s) {
    const uint16_t* wrow = W + (size_t)(s * HD + j) * K;
    uint4 wv = reinterpret_cast<const uint4*>(wrow + lane * 8)[0];
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      a0 = fmaf(lf[i], to_f(wp[i]), a0);
      a1 = fmaf(lf[i + 1], to_f(wp[i + 1]), a1);
    }
    float a = a0 + a1;
#pragma unroll
    for (int d = 16; d; d >>= 1) a += __shfl_down(a, d, 32);
    a = __shfl(a, 0, 32);
    sum += (1.f / (1.f + __expf(-a))) * to_f(xrow[s * HD + j]);
  }
  if (lane == 0) {
    float o = sum * (1.f / (float)HC);
    uint32_t u = __float_as_uint(o);
    OUT[(size_t)m * HD + j] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
  }
}
}
extern "C" {
int q4_hc_candidate_abi_version() { return 2; }
static int launch_impl(const void* L, int ldL, const void* W, const void* X, void* OUT,
                       int M, int K, int hc, int hd, hipStream_t st, bool apply_silu) {
  if (hc != 4 || hd != 2048 || K != 256 || M < 1 || M > 16) return -4;
  dim3 grid((unsigned)((hd + 7) / 8), (unsigned)M);
  if (apply_silu)
    q4hcf::up_gate_mix_warp_silu<4,2048><<<grid, 256, 0, st>>>(
        (const uint16_t*)L, ldL, (const uint16_t*)W, (const uint16_t*)X, (uint16_t*)OUT, M);
  else
    q4hcf::up_gate_mix_warp<4,2048,false><<<grid, 256, 0, st>>>(
        (const uint16_t*)L, ldL, (const uint16_t*)W, (const uint16_t*)X, (uint16_t*)OUT, M);
  return (int)hipGetLastError();
}
int q4_hc_up_gate_mix_strided(const void* L, int ldL, const void* W, const void* X, void* OUT,
                              int M, int K, int hc, int hd, hipStream_t st) {
  return launch_impl(L, ldL, W, X, OUT, M, K, hc, hd, st, false);
}
int q4_hc_up_gate_mix_silu_strided(const void* L, int ldL, const void* W, const void* X, void* OUT,
                                   int M, int K, int hc, int hd, hipStream_t st) {
  return launch_impl(L, ldL, W, X, OUT, M, K, hc, hd, st, true);
}
int q4_hc_up_gate_mix(const void* L, const void* W, const void* X, void* OUT,
                      int M, int K, int hc, int hd, hipStream_t st) {
  return q4_hc_up_gate_mix_strided(L, 256, W, X, OUT, M, K, hc, hd, st);
}
}
