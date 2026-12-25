// Probe: reproduce FlagGems fused_moe_kernel BF16 tl.dot accumulation with du_mma (16x16x16 mmac),
// K streamed 16 at a time in natural order, accumulator chained in FP32.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <du_mma.h>
using namespace du::dumma;
#define PAD 0
#define LD (16 + PAD)

__global__ void mmac_chain_kernel(const __hip_bfloat16* __restrict__ X,
                                  const __hip_bfloat16* __restrict__ Wused,
                                  float* __restrict__ Cout,
                                  int M, int K, int N, int TOPK) {
  const int b = blockIdx.x;
  const int ntile = b % (N / 16);
  const int s = b / (N / 16);
  const int m = s / TOPK;
  const int lane = threadIdx.x;
  const int n0 = ntile * 16;
  __shared__ __hip_bfloat16 sA[16][LD];
  __shared__ __hip_bfloat16 sB[16][LD];
  // zero A rows 1..15 once (only row0 carries x[m])
  for (int i = lane; i < 16 * LD; i += 64) sA[i / LD][i % LD] = __float2bfloat16(0.f);
  DUFragment<accumulator, 16, 16, 16, float> acc;
  du_fill_fragment(acc, 0.0f);
  const __hip_bfloat16* w = Wused + (size_t)s * N * K;
  const __hip_bfloat16* x = X + (size_t)m * K;
  for (int k0 = 0; k0 < K; k0 += 16) {
    // fill B tile [16 K rows][16 N cols]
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
    du_load_matrix_sync(fa, &sA[0][0], LD);
    du_load_matrix_sync(fb, &sB[0][0], LD);
    du_mma_sync(acc, fa, fb, acc);
    __syncthreads();
  }
  du_store_matrix_sync(Cout + (size_t)b * 16 * 16, acc, 16, mem_row_major);
}

extern "C" int mmac_chain_probe(const void* X, const void* Wused, void* Cout,
                                int M, int K, int N, int TOPK, hipStream_t stream) {
  int S = M * TOPK;
  mmac_chain_kernel<<<S * (N / 16), 64, 0, stream>>>(
      (const __hip_bfloat16*)X, (const __hip_bfloat16*)Wused, (float*)Cout, M, K, N, TOPK);
  return 0;
}
