// Probe per-slot down: X is [S, K=256] (one GU row per token-expert slot),
// Wused is [S, N=2048, K=256] (w2[eid[s]]), du_mma 16x16x16 chain over K.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <du_mma.h>
using namespace du::dumma;
__global__ void mmac_down_kernel(const __hip_bfloat16* __restrict__ X,
                                 const __hip_bfloat16* __restrict__ Wused,
                                 float* __restrict__ Cout,
                                 int S, int K, int N) {
  const int b = blockIdx.x;
  const int ntile = b % (N / 16);
  const int s = b / (N / 16);
  const int lane = threadIdx.x;
  const int n0 = ntile * 16;
  __shared__ __hip_bfloat16 sA[16][16];
  __shared__ __hip_bfloat16 sB[16][16];
  for (int i = lane; i < 256; i += 64) sA[i >> 4][i & 15] = __float2bfloat16(0.f);
  DUFragment<accumulator, 16, 16, 16, float> acc;
  du_fill_fragment(acc, 0.0f);
  const __hip_bfloat16* w = Wused + (size_t)s * N * K;
  const __hip_bfloat16* x = X + (size_t)s * K;
  for (int k0 = 0; k0 < K; k0 += 16) {
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      int idx = lane + t * 64;
      int r = idx >> 4, c = idx & 15;
      sB[r][c] = w[(size_t)(n0 + c) * K + (k0 + r)];
    }
    if (lane < 16) sA[0][lane] = x[k0 + lane];
    __syncthreads();
    DUFragment<matrix_a, 16, 16, 16, __hip_bfloat16, row_major> fa;
    DUFragment<matrix_b, 16, 16, 16, __hip_bfloat16, row_major> fb;
    du_load_matrix_sync(fa, &sA[0][0], 16);
    du_load_matrix_sync(fb, &sB[0][0], 16);
    du_mma_sync(acc, fa, fb, acc);
    __syncthreads();
  }
  du_store_matrix_sync(Cout + (size_t)b * 16 * 16, acc, 16, mem_row_major);
}
extern "C" int mmac_down_probe(const void* X, const void* Wused, void* Cout,
                               int S, int K, int N, hipStream_t stream) {
  mmac_down_kernel<<<S * (N / 16), 64, 0, stream>>>(
      (const __hip_bfloat16*)X, (const __hip_bfloat16*)Wused, (float*)Cout, S, K, N);
  return 0;
}
