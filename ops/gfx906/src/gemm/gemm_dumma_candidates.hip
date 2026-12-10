// Parameterized DUMMA GEMM candidate matrix for gfx936.
//
// Purpose: gemm_dumma.hip proved the matrix core path (v_mmac) works with a
// single 128x128/BK32/4-wave configuration. This file turns the same kernel
// into a template over (BM, BN, BK, double-buffering), derives the wave count
// from the tile, and instantiates every candidate that fits the LDS budget.
// One Slurm job compiles all candidates and runs CPU reference checks, so the
// BW machine later gets a one-shot autotune set instead of one hardcoded tile.
//
// Layout rule: each wave always owns exactly 64x64 of the output (4x4 MMA
// fragments).  Waves are laid out column-major inside the block like the
// original: wave = (wm_row >> 6) * (BN/64) + (wn_col >> 6).  VGPR pressure is
// therefore identical per wave for every candidate (256 VGPR worst case);
// candidates differ in LDS, wave count and K-streaming only.
//
// Fallback contract stays intact: host wrapper returns -1 on shapes the tile
// cannot cover and the caller keeps the FMA path. No silent degradation.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <du_mma.h>

using namespace du::dumma;

template <int BM, int BN, int BK, int WAVES, bool DBL>
__global__ __launch_bounds__(WAVES* 64) void gemm_bf16_dumma_tmpl(
        const __hip_bfloat16* __restrict__ A, const __hip_bfloat16* __restrict__ B,
        float* __restrict__ C, int M, int N, int K) {
    constexpr int PAD = 8;
    __shared__ __hip_bfloat16 sA[(DBL ? 2 : 1)][BM][BK + PAD];
    __shared__ __hip_bfloat16 sB[(DBL ? 2 : 1)][BK][BN + PAD];

    const int tid = threadIdx.x;
    const int nw = BN / 64;                    // waves per block row
    const int wave = tid >> 6;                 // 0..WAVES-1
    const int wm = (wave / nw) * 64;           // wave row offset in block
    const int wn = (wave % nw) * 64;           // wave col offset in block

    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;

    DUFragment<accumulator, 16, 16, 16, float> acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) du_fill_fragment(acc[i][j], 0.0f);

    const int stage = 0;                       // staging slot for prefetch
    for (int k0 = 0; k0 < K; k0 += BK) {
        // Global -> LDS for this k-chunk.
#pragma unroll
        for (int t = 0; t < (BM * BK) / (WAVES * 64); ++t) {
            int idx = tid + t * WAVES * 64;
            int r = idx / BK, c = idx % BK;
            int gr = row0 + r, gc = k0 + c;
            sA[stage][r][c] = (gr < M && gc < K) ? A[(size_t)gr * K + gc]
                                                 : __float2bfloat16(0.f);
        }
#pragma unroll
        for (int t = 0; t < (BK * BN) / (WAVES * 64); ++t) {
            int idx = tid + t * WAVES * 64;
            int r = idx / BN, c = idx % BN;
            int gr = k0 + r, gc = col0 + c;
            sB[stage][r][c] = (gr < K && gc < N) ? B[(size_t)gr * N + gc]
                                                 : __float2bfloat16(0.f);
        }
        __syncthreads();

        // MMA over the 16-wide sub-chunks of BK.
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            DUFragment<matrix_a, 16, 16, 16, __hip_bfloat16, row_major> fa[4];
            DUFragment<matrix_b, 16, 16, 16, __hip_bfloat16, row_major> fb[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                du_load_matrix_sync(fa[i], &sA[stage][wm + i * 16][kk], BK + PAD);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                du_load_matrix_sync(fb[j], &sB[stage][kk][wn + j * 16], BN + PAD);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    du_mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        __syncthreads();
    }

    // Aligned shapes only: host wrapper refuses anything else.
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            du_store_matrix_sync(&C[(size_t)(row0 + wm + i * 16) * N + col0 + wn + j * 16],
                                 acc[i][j], N, mem_row_major);
}

// Host helper: dispatch one instantiation, refuse shapes the tile cannot cover.
template <int BM, int BN, int BK, bool DBL>
static int q4_gemm_launch(const void* A, const void* B, void* C,
                          int M, int N, int K, hipStream_t stream) {
    constexpr int WAVES = BM * BN / 4096;      // each wave owns 64x64
    if (M % BM || N % BN) return -1;           // caller keeps the FMA kernel
    dim3 grid(N / BN, M / BM);
    gemm_bf16_dumma_tmpl<BM, BN, BK, WAVES, DBL><<<grid, WAVES * 64, 0, stream>>>(
        (const __hip_bfloat16*)A, (const __hip_bfloat16*)B, (float*)C, M, N, K);
    return 0;
}

// ---- Candidate registry --------------------------------------------------
// One entry per viable (BM, BN, BK, DBL).  Viability rule: single-buffer LDS
// (BM*BK + BK*BN)*2B <= 48KB; double-buffer <= 48KB too, else dropped.
// 48KB leaves headroom under the 64KB LDS per CU.

extern "C" int q4_gemm_dumma_c00(const void* A, const void* B, void* C, int M, int N, int K, hipStream_t s)
{ return q4_gemm_launch<64, 64, 32, false>(A, B, C, M, N, K, s); }
extern "C" int q4_gemm_dumma_c01(const void* A, const void* B, void* C, int M, int N, int K, hipStream_t s)
{ return q4_gemm_launch<64, 64, 32, true>(A, B, C, M, N, K, s); }
extern "C" int q4_gemm_dumma_c02(const void* A, const void* B, void* C, int M, int N, int K, hipStream_t s)
{ return q4_gemm_launch<64, 64, 64, false>(A, B, C, M, N, K, s); }
extern "C" int q4_gemm_dumma_c03(const void* A, const void* B, void* C, int M, int N, int K, hipStream_t s)
{ return q4_gemm_launch<64, 64, 64, true>(A, B, C, M, N, K, s); }
extern "C" int q4_gemm_dumma_c04(const void* A, const void* B, void* C, int M, int N, int K, hipStream_t s)
{ return q4_gemm_launch<64, 128, 32, false>(A, B, C, M, N, K, s); }
extern "C" int q4_gemm_dumma_c05(const void* A, const void* B, void* C, int M, int N, int K, hipStream_t s)
{ return q4_gemm_launch<64, 128, 32, true>(A, B, C, M, N, K, s); }
extern "C" int q4_gemm_dumma_c06(const void* A, const void* B, void* C, int M, int N, int K, hipStream_t s)
{ return q4_gemm_launch<128, 64, 32, false>(A, B, C, M, N, K, s); }
extern "C" int q4_gemm_dumma_c07(const void* A, const void* B, void* C, int M, int N, int K, hipStream_t s)
{ return q4_gemm_launch<128, 64, 32, true>(A, B, C, M, N, K, s); }
extern "C" int q4_gemm_dumma_c08(const void* A, const void* B, void* C, int M, int N, int K, hipStream_t s)
{ return q4_gemm_launch<128, 128, 16, false>(A, B, C, M, N, K, s); }
extern "C" int q4_gemm_dumma_c09(const void* A, const void* B, void* C, int M, int N, int K, hipStream_t s)
{ return q4_gemm_launch<128, 128, 16, true>(A, B, C, M, N, K, s); }
extern "C" int q4_gemm_dumma_c10(const void* A, const void* B, void* C, int M, int N, int K, hipStream_t s)
{ return q4_gemm_launch<128, 128, 32, false>(A, B, C, M, N, K, s); }
extern "C" int q4_gemm_dumma_c11(const void* A, const void* B, void* C, int M, int N, int K, hipStream_t s)
{ return q4_gemm_launch<128, 128, 32, true>(A, B, C, M, N, K, s); }
extern "C" int q4_gemm_dumma_c12(const void* A, const void* B, void* C, int M, int N, int K, hipStream_t s)
{ return q4_gemm_launch<128, 128, 64, false>(A, B, C, M, N, K, s); }
extern "C" int q4_gemm_dumma_c13(const void* A, const void* B, void* C, int M, int N, int K, hipStream_t s)
{ return q4_gemm_launch<128, 256, 32, false>(A, B, C, M, N, K, s); }
extern "C" int q4_gemm_dumma_c14(const void* A, const void* B, void* C, int M, int N, int K, hipStream_t s)
{ return q4_gemm_launch<128, 256, 32, true>(A, B, C, M, N, K, s); }
extern "C" int q4_gemm_dumma_c15(const void* A, const void* B, void* C, int M, int N, int K, hipStream_t s)
{ return q4_gemm_launch<128, 256, 64, false>(A, B, C, M, N, K, s); }
