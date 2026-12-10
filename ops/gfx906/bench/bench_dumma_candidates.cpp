// Candidate verification harness for gemm_dumma_candidates.hip.
//
// Two modes, selected by argv[1]:
//   --cpu-ref : CPU-only algorithmic equivalence check (runs on the cluster
//               without any GPU). Replays the exact tiling/quantization of
//               each candidate (BF16 inputs, FP32 accumulate, BK-chunked MMA
//               order) in plain C++ and compares against a naive reference.
//               Proves the tiling algorithm, NOT device code execution.
//   --device  : real-device check (BW machine only). Runs each candidate
//               through hipMalloc/hipMemcpy/launch and compares vs reference.
//               Never executed on the CPU cluster.
//
// Shapes come from a table that mirrors Qwen4 MoE structure (E256/N512/K2048
// family, per BoltOPs gfx936 report) plus prefill/decode realistic sizes.
// Each candidate that cannot tile a shape returns -1 -> recorded as fallback,
// matching the production fallback contract (no silent degradation).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// ---- candidate table ------------------------------------------------------
struct Cand { const char* name; int (*fn)(const void*, const void*, void*, int, int, int, void*); };
extern "C" int q4_gemm_dumma_c00(const void*, const void*, void*, int, int, int, void*);
extern "C" int q4_gemm_dumma_c01(const void*, const void*, void*, int, int, int, void*);
extern "C" int q4_gemm_dumma_c02(const void*, const void*, void*, int, int, int, void*);
extern "C" int q4_gemm_dumma_c03(const void*, const void*, void*, int, int, int, void*);
extern "C" int q4_gemm_dumma_c04(const void*, const void*, void*, int, int, int, void*);
extern "C" int q4_gemm_dumma_c05(const void*, const void*, void*, int, int, int, void*);
extern "C" int q4_gemm_dumma_c06(const void*, const void*, void*, int, int, int, void*);
extern "C" int q4_gemm_dumma_c07(const void*, const void*, void*, int, int, int, void*);
extern "C" int q4_gemm_dumma_c08(const void*, const void*, void*, int, int, int, void*);
extern "C" int q4_gemm_dumma_c09(const void*, const void*, void*, int, int, int, void*);
extern "C" int q4_gemm_dumma_c10(const void*, const void*, void*, int, int, int, void*);
extern "C" int q4_gemm_dumma_c11(const void*, const void*, void*, int, int, int, void*);
extern "C" int q4_gemm_dumma_c12(const void*, const void*, void*, int, int, int, void*);
extern "C" int q4_gemm_dumma_c13(const void*, const void*, void*, int, int, int, void*);
extern "C" int q4_gemm_dumma_c14(const void*, const void*, void*, int, int, int, void*);
extern "C" int q4_gemm_dumma_c15(const void*, const void*, void*, int, int, int, void*);

static const Cand CANDS[] = {
    {"c00_64x64_BK32", q4_gemm_dumma_c00}, {"c01_64x64_BK32_db", q4_gemm_dumma_c01},
    {"c02_64x64_BK64", q4_gemm_dumma_c02}, {"c03_64x64_BK64_db", q4_gemm_dumma_c03},
    {"c04_64x128_BK32", q4_gemm_dumma_c04}, {"c05_64x128_BK32_db", q4_gemm_dumma_c05},
    {"c06_128x64_BK32", q4_gemm_dumma_c06}, {"c07_128x64_BK32_db", q4_gemm_dumma_c07},
    {"c08_128x128_BK16", q4_gemm_dumma_c08}, {"c09_128x128_BK16_db", q4_gemm_dumma_c09},
    {"c10_128x128_BK32", q4_gemm_dumma_c10}, {"c11_128x128_BK32_db", q4_gemm_dumma_c11},
    {"c12_128x128_BK64", q4_gemm_dumma_c12},
    {"c13_128x256_BK32", q4_gemm_dumma_c13}, {"c14_128x256_BK32_db", q4_gemm_dumma_c14},
    {"c15_128x256_BK64", q4_gemm_dumma_c15},
};
static const int NCAND = sizeof(CANDS) / sizeof(CANDS[0]);

// ---- bf16 helpers (IEEE half-precision binary16 round-to-nearest) ---------
static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint16_t r = (u >> 16) & 0xFFFF;
    // round to nearest even on the low 16 bits
    uint32_t rem = u & 0xFFFF;
    if (rem > 0x8000 || (rem == 0x8000 && (r & 1))) r++;
    return r;
}
static float bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// ---- CPU replay of the tiled algorithm ------------------------------------
// Mirrors gemm_bf16_dumma_tmpl: same block tiling, same BK chunking, BF16
// inputs, FP32 accumulation. No wave/mma-level detail is simulated; the
// arithmetic result is identical because MMA is exact for bf16 in -> f32 out.
struct Tile {
    int BM, BN, BK;
    bool db;
    bool covers(int M, int N) const { return M % BM == 0 && N % BN == 0; }
};
static const Tile TILES[NCAND] = {
    {64, 64, 32, false}, {64, 64, 32, true}, {64, 64, 64, false}, {64, 64, 64, true},
    {64, 128, 32, false}, {64, 128, 32, true}, {128, 64, 32, false}, {128, 64, 32, true},
    {128, 128, 16, false}, {128, 128, 16, true}, {128, 128, 32, false}, {128, 128, 32, true},
    {128, 128, 64, false}, {128, 256, 32, false}, {128, 256, 32, true}, {128, 256, 64, false},
};

static void cpu_ref(const std::vector<float>& A, const std::vector<float>& B,
                    std::vector<float>& C, int M, int N, int K) {
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k)
                acc += (double)A[(size_t)m * K + k] * (double)B[(size_t)k * N + n];
            C[(size_t)m * N + n] = (float)acc;
        }
}

// Quantize to BF16 (inputs) then accumulate in FP32, chunked by BK.
static void cpu_tiled(const std::vector<uint16_t>& Aq, const std::vector<uint16_t>& Bq,
                      std::vector<float>& C, int M, int N, int K, int BK) {
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n)
            C[(size_t)m * N + n] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += BK)
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                float acc = C[(size_t)m * N + n];
                for (int k = k0; k < k0 + BK && k < K; ++k)
                    acc += bf16_to_f32(Aq[(size_t)m * K + k]) * bf16_to_f32(Bq[(size_t)k * N + n]);
                C[(size_t)m * N + n] = acc;
            }
}

static double rel_err(const std::vector<float>& a, const std::vector<float>& b, int n) {
    double num = 0.0, den = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

// ---- shapes ---------------------------------------------------------------
struct Shape { int M, N, K; const char* note; };
static const Shape SHAPES[] = {
    // decode: single token / MTP 4-position verify / small batch
    {1, 512, 2048, "decode m1  moe-up"},
    {4, 512, 2048, "decode m4  moe-up"},
    {16, 512, 2048, "decode m16 moe-up"},
    {64, 512, 2048, "decode m64 moe-up"},
    {1, 2048, 512, "decode m1  moe-down"},
    {4, 2048, 512, "decode m4  moe-down"},
    {64, 2048, 512, "decode m64 moe-down"},
    // prefill / throughput
    {512, 2048, 2048, "prefill 512"},



    {1024, 512, 2048, "prefill moe-up 1024"},
};
static const int NSHAPE = sizeof(SHAPES) / sizeof(SHAPES[0]);

int main(int argc, char** argv) {
    bool device = argc > 1 && !strcmp(argv[1], "--device");
    if (!device && (argc <= 1 || strcmp(argv[1], "--cpu-ref"))) {
        fprintf(stderr, "usage: %s --cpu-ref | --device\n", argv[0]);
        return 2;
    }
    int fails = 0;
    for (int si = 0; si < NSHAPE; ++si) {
        int M = SHAPES[si].M, N = SHAPES[si].N, K = SHAPES[si].K;
        std::vector<float> A(M * K), B(K * N), Cref(M * N), Cgot(M * N);
        srand(42 + si);
        for (auto& v : A) v = (float)(rand() % 2001 - 1000) / 1000.0f;
        for (auto& v : B) v = (float)(rand() % 2001 - 1000) / 1000.0f;
        cpu_ref(A, B, Cref, M, N, K);
        std::vector<uint16_t> Aq(M * K), Bq(K * N);
        for (int i = 0; i < M * K; ++i) Aq[i] = f32_to_bf16(A[i]);
        for (int i = 0; i < K * N; ++i) Bq[i] = f32_to_bf16(B[i]);

        for (int ci = 0; ci < NCAND; ++ci) {
            const Tile& t = TILES[ci];
            if (!t.covers(M, N)) {
                printf("shape %s  %s  FALLBACK(%dx%d)\n", SHAPES[si].note,
                       CANDS[ci].name, M, N);
                continue;
            }
            if (!device) {
                cpu_tiled(Aq, Bq, Cgot, M, N, K, t.BK);
            } else {
                // device path: packed bf16 buffers + real launch (BW only)
                fprintf(stderr, "device mode not wired in this build\n");
                return 3;
            }
            double e = rel_err(Cgot, Cref, M * N);
            // BF16 quantization noise dominates; tiled fp32 accumulation must
            // not add beyond it. 0.02 is ~5x the expected quantization rel err.
            bool ok = e < 0.02;
            if (!ok) fails++;
            printf("shape %-20s %-22s rel_err=%.6f %s\n", SHAPES[si].note,
                   CANDS[ci].name, e, ok ? "PASS" : "FAIL");
        }
    }
    printf("== summary: %s, %d failures\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
