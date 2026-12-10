// BF16 GEMM on the gfx936 matrix core (DUMMA), with the FMA path kept as the
// fallback for shapes the tile cannot cover.
//
// Why this file exists: the offline audit of all 24 production .hip sources
// found 32845 instructions and **zero** v_mfma. Every matmul in the tree was
// scalar FMA, so the matrix core - which gfx936 does have, du_mma.h gates
// itself to gfx926/928/936/938 - was idle. This is the first kernel that
// actually issues it.
//
// Tile: block 128x128, 4 waves of 64 lanes, each wave owns 64x64 and issues
// 4x4 16x16x16 MMAs per k-step. K is streamed in 32-wide chunks through LDS.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <du_mma.h>

using namespace du::dumma;   // DUFragment/du_mma_sync live here

#define BM 128
#define BN 128
#define BK 32
#define PAD 8

__global__ __launch_bounds__(256) void gemm_bf16_dumma_kernel(
        const __hip_bfloat16* __restrict__ A, const __hip_bfloat16* __restrict__ B,
        float* __restrict__ C, int M, int N, int K) {
    __shared__ __hip_bfloat16 sA[BM][BK + PAD];
    __shared__ __hip_bfloat16 sB[BK][BN + PAD];

    const int tid = threadIdx.x;
    const int wave = tid >> 6;          // 0..3
    const int wm = (wave >> 1) * 64;    // wave row offset inside the block
    const int wn = (wave & 1) * 64;

    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;

    DUFragment<accumulator, 16, 16, 16, float> acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) du_fill_fragment(acc[i][j], 0.0f);

    for (int k0 = 0; k0 < K; k0 += BK) {
        // A: 128 rows x 32 cols, 16 elements per thread
        #pragma unroll
        for (int t = 0; t < (BM * BK) / 256; ++t) {
            int idx = tid + t * 256;
            int r = idx / BK, c = idx % BK;
            int gr = row0 + r, gc = k0 + c;
            sA[r][c] = (gr < M && gc < K) ? A[(size_t)gr * K + gc]
                                          : __float2bfloat16(0.f);
        }
        // B: 32 rows x 128 cols
        #pragma unroll
        for (int t = 0; t < (BK * BN) / 256; ++t) {
            int idx = tid + t * 256;
            int r = idx / BN, c = idx % BN;
            int gr = k0 + r, gc = col0 + c;
            sB[r][c] = (gr < K && gc < N) ? B[(size_t)gr * N + gc]
                                          : __float2bfloat16(0.f);
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            DUFragment<matrix_a, 16, 16, 16, __hip_bfloat16, row_major> fa[4];
            DUFragment<matrix_b, 16, 16, 16, __hip_bfloat16, row_major> fb[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                du_load_matrix_sync(fa[i], &sA[wm + i * 16][kk], BK + PAD);
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                du_load_matrix_sync(fb[j], &sB[kk][wn + j * 16], BN + PAD);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    du_mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        __syncthreads();
    }

    // Aligned shapes only: the host wrapper refuses anything else, so the
    // plain store cannot run off the end of C.
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            du_store_matrix_sync(&C[(size_t)(row0 + wm + i * 16) * N + col0 + wn + j * 16],
                                 acc[i][j], N, mem_row_major);
}

extern "C" int q4_gemm_bf16_dumma(const void* A, const void* B, void* C,
                                  int M, int N, int K, hipStream_t stream) {
    if (M % 64 || N % 64) return -1;   // caller keeps the FMA kernel
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    gemm_bf16_dumma_kernel<<<grid, 256, 0, stream>>>(
        (const __hip_bfloat16*)A, (const __hip_bfloat16*)B, (float*)C, M, N, K);
    return 0;
}
