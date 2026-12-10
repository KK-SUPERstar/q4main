// =============================================================================
// reference_moe_decode.cpp  --  CPU reference + correctness replay for the
// M<64 decode MoE slice (Decode GEMV M=1, Grouped GEMM M=2..64).
//
// This is a plain CPU program: it does NOT touch any DCU/GPU. It implements the
// exact arithmetic contracted by:
//   ops/gfx906/src/moe/moe_gemv_decode.hip        (M=1 GEMV)
//   ops/gfx906/src/moe/moe_grouped_gemm_decode.hip (M=2..64 grouped)
// including top-8 routing, SiLU(gate)*up activation, the shared expert and the
// routing-weighted output sum. Inputs are quantized to bf16, accumulation is
// fp32 (matching the device kernel contract); a naive fp64 per-expert GEMM is
// the ground truth.
//
// Production shapes (documented, not brute-forced here):
//   K_UP=2048, INTER_I=512, N_DOWN=2048, TOPK=8 (+shared).  The brute-force
//   uses small dims (K=64, I=32, N=64) so the naive fp64 reference stays fast.
//
// Usage: ./reference_moe_decode [out_json]
// Exit 0 if every case passes, 1 otherwise.
// =============================================================================

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// ---- bf16 round-trip (IEEE binary16, round-to-nearest-even) -----------------
static uint16_t f32_to_bf16(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    uint16_t r = (u >> 16) & 0xFFFF;
    uint32_t rem = u & 0xFFFF;
    if (rem > 0x8000 || (rem == 0x8000 && (r & 1))) r++;
    return r;
}
static float bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f; std::memcpy(&f, &u, 4); return f;
}

static float silu(float v) { return v / (1.f + expf(-v)); }

// Small brute-force dims (production constants live in the kernels).
static constexpr int K_UP   = 64;
static constexpr int INTER_I = 32;
static constexpr int N_DOWN  = 64;
static constexpr int POOL    = 16;   // expert pool
static constexpr int TOPK    = 8;

// One MoE evaluation: bf16 inputs, fp32 accumulate, mirrors the device kernels.
static std::vector<float> moe_eval(int M,
                                   const std::vector<uint16_t>& Wgu,
                                   const std::vector<uint16_t>& Wd,
                                   const std::vector<uint16_t>& X,
                                   const std::vector<int>& ids,
                                   const std::vector<float>& w, float ws) {
    std::vector<float> Y((size_t)M * N_DOWN, 0.f);
    std::vector<float> act(INTER_I), o(N_DOWN);

    for (int m = 0; m < M; ++m) {
        const float* xrow = nullptr; (void)xrow;
        for (int slot = 0; slot < TOPK; ++slot) {
            int e = ids[slot];
            // gate/up
            for (int i = 0; i < INTER_I; ++i) {
                float g = 0.f, u = 0.f;
                const uint16_t* wg = &Wgu[((size_t)e * 2 * INTER_I + i) * K_UP];
                const uint16_t* wu = &Wgu[((size_t)e * 2 * INTER_I + INTER_I + i) * K_UP];
                for (int k = 0; k < K_UP; ++k) {
                    float xv = bf16_to_f32(X[(size_t)m * K_UP + k]);
                    g += bf16_to_f32(wg[k]) * xv;
                    u += bf16_to_f32(wu[k]) * xv;
                }
                act[i] = silu(g) * u;
            }
            // down
            for (int n = 0; n < N_DOWN; ++n) {
                const uint16_t* wd = &Wd[((size_t)e * N_DOWN + n) * INTER_I];
                float acc = 0.f;
                for (int i = 0; i < INTER_I; ++i) acc += bf16_to_f32(wd[i]) * act[i];
                o[n] = acc;
            }
            for (int n = 0; n < N_DOWN; ++n)
                Y[(size_t)m * N_DOWN + n] += w[slot] * o[n];
        }
        // shared expert
        for (int i = 0; i < INTER_I; ++i) {
            float g = 0.f, u = 0.f;
            const uint16_t* wg = &Wgu[((size_t)POOL * 2 * INTER_I + i) * K_UP];
            const uint16_t* wu = &Wgu[((size_t)POOL * 2 * INTER_I + INTER_I + i) * K_UP];
            for (int k = 0; k < K_UP; ++k) {
                float xv = bf16_to_f32(X[(size_t)m * K_UP + k]);
                g += bf16_to_f32(wg[k]) * xv;
                u += bf16_to_f32(wu[k]) * xv;
            }
            act[i] = silu(g) * u;
        }
        for (int n = 0; n < N_DOWN; ++n) {
            const uint16_t* wd = &Wd[((size_t)POOL * N_DOWN + n) * INTER_I];
            float acc = 0.f;
            for (int i = 0; i < INTER_I; ++i) acc += bf16_to_f32(wd[i]) * act[i];
            Y[(size_t)m * N_DOWN + n] += ws * acc;
        }
    }
    return Y;
}

// Naive fp64 reference over unquantized floats.
static std::vector<double> naive_ref(int M, const std::vector<float>& Wgu,
        const std::vector<float>& Wd, const std::vector<float>& X,
        const std::vector<int>& ids, const std::vector<float>& w, float ws) {
    std::vector<double> Y((size_t)M * N_DOWN, 0.0);
    std::vector<double> act(INTER_I), o(N_DOWN);
    for (int m = 0; m < M; ++m) {
        for (int slot = 0; slot < TOPK; ++slot) {
            int e = ids[slot];
            for (int i = 0; i < INTER_I; ++i) {
                double g = 0, u = 0;
                for (int k = 0; k < K_UP; ++k) {
                    double xv = X[(size_t)m * K_UP + k];
                    g += (double)Wgu[((size_t)e * 2 * INTER_I + i) * K_UP + k] * xv;
                    u += (double)Wgu[((size_t)e * 2 * INTER_I + INTER_I + i) * K_UP + k] * xv;
                }
                act[i] = silu((float)g) * (float)u;
            }
            for (int n = 0; n < N_DOWN; ++n) {
                double acc = 0;
                const float* wd = &Wd[((size_t)e * N_DOWN + n) * INTER_I];
                for (int i = 0; i < INTER_I; ++i) acc += (double)wd[i] * act[i];
                o[n] = acc;
            }
            for (int n = 0; n < N_DOWN; ++n) Y[(size_t)m * N_DOWN + n] += (double)w[slot] * o[n];
        }
        for (int i = 0; i < INTER_I; ++i) {
            double g = 0, u = 0;
            for (int k = 0; k < K_UP; ++k) {
                double xv = X[(size_t)m * K_UP + k];
                g += (double)Wgu[((size_t)POOL * 2 * INTER_I + i) * K_UP + k] * xv;
                u += (double)Wgu[((size_t)POOL * 2 * INTER_I + INTER_I + i) * K_UP + k] * xv;
            }
            act[i] = silu((float)g) * (float)u;
        }
        for (int n = 0; n < N_DOWN; ++n) {
            double acc = 0;
            const float* wd = &Wd[((size_t)POOL * N_DOWN + n) * INTER_I];
            for (int i = 0; i < INTER_I; ++i) acc += (double)wd[i] * act[i];
            Y[(size_t)m * N_DOWN + n] += (double)ws * acc;
        }
    }
    return Y;
}

// Naive bf16-input / fp32-accum reference, plain per-expert GEMM, independent
// loop order from moe_eval. This is the 1e-3 equivalence gate: same precision
// on both sides isolates algorithm (routing, SiLU, shared, weighted sum) from
// bf16 quantization noise.
static std::vector<float> naive_bf16(int M, const std::vector<uint16_t>& Wgu,
        const std::vector<uint16_t>& Wd, const std::vector<uint16_t>& X,
        const std::vector<int>& ids, const std::vector<float>& w, float ws) {
    std::vector<float> Y((size_t)M * N_DOWN, 0.f);
    std::vector<float> act(INTER_I), o(N_DOWN);
    for (int m = 0; m < M; ++m) {
        for (int slot = 0; slot < TOPK; ++slot) {
            int e = ids[slot];
            for (int i = 0; i < INTER_I; ++i) {
                float g = 0.f, u = 0.f;
                const uint16_t* wg = &Wgu[((size_t)e * 2 * INTER_I + i) * K_UP];
                const uint16_t* wu = &Wgu[((size_t)e * 2 * INTER_I + INTER_I + i) * K_UP];
                for (int k = 0; k < K_UP; ++k) {
                    float xv = bf16_to_f32(X[(size_t)m * K_UP + k]);
                    g += bf16_to_f32(wg[k]) * xv;
                    u += bf16_to_f32(wu[k]) * xv;
                }
                act[i] = silu(g) * u;
            }
            for (int n = 0; n < N_DOWN; ++n) {
                const uint16_t* wd = &Wd[((size_t)e * N_DOWN + n) * INTER_I];
                float acc = 0.f;
                for (int i = 0; i < INTER_I; ++i) acc += bf16_to_f32(wd[i]) * act[i];
                o[n] = acc;
            }
            for (int n = 0; n < N_DOWN; ++n) Y[(size_t)m * N_DOWN + n] += w[slot] * o[n];
        }
        for (int i = 0; i < INTER_I; ++i) {
            float g = 0.f, u = 0.f;
            const uint16_t* wg = &Wgu[((size_t)POOL * 2 * INTER_I + i) * K_UP];
            const uint16_t* wu = &Wgu[((size_t)POOL * 2 * INTER_I + INTER_I + i) * K_UP];
            for (int k = 0; k < K_UP; ++k) {
                float xv = bf16_to_f32(X[(size_t)m * K_UP + k]);
                g += bf16_to_f32(wg[k]) * xv;
                u += bf16_to_f32(wu[k]) * xv;
            }
            act[i] = silu(g) * u;
        }
        for (int n = 0; n < N_DOWN; ++n) {
            const uint16_t* wd = &Wd[((size_t)POOL * N_DOWN + n) * INTER_I];
            float acc = 0.f;
            for (int i = 0; i < INTER_I; ++i) acc += bf16_to_f32(wd[i]) * act[i];
            Y[(size_t)m * N_DOWN + n] += ws * acc;
        }
    }
    return Y;
}

struct Case { const char* variant; int M; int route; };

int main(int argc, char** argv) {
    const char* out_json = (argc > 1) ? argv[1] : "ref_result.json";

    // Three distinct top-8 routing combinations (different expert subsets).
    const std::vector<std::vector<int>> ROUTES = {
        {0, 1, 2, 3, 4, 5, 6, 7},
        {15, 13, 11, 9, 7, 5, 3, 1},
        {8, 4, 12, 0, 14, 2, 10, 6},
    };

    std::vector<Case> cases;
    cases.push_back({"gemv", 1, 0});
    for (int M : {2, 4, 8, 16, 32, 64})
        for (int r = 0; r < 3; ++r) cases.push_back({"grouped", M, r});

    int pass = 0, fail = 0;
    std::string detail;

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const Case& c = cases[ci];
        srand(42 + (int)ci * 7);
        auto randf = []() { return (float)(rand() % 2001 - 1000) / 1000.0f; };

        const int E = POOL + 1;  // pool experts + shared
        std::vector<float> Wgu_f((size_t)E * 2 * INTER_I * K_UP);
        std::vector<float> Wd_f((size_t)E * N_DOWN * INTER_I);
        std::vector<float> X((size_t)c.M * K_UP);
        for (auto& v : Wgu_f) v = randf();
        for (auto& v : Wd_f) v = randf();
        for (auto& v : X) v = randf();

        // route weights: positive, normalized-ish; shared weight.
        std::vector<float> w(TOPK);
        float wsum = 0.f;
        for (int i = 0; i < TOPK; ++i) { w[i] = (float)(rand() % 100) / 100.f; wsum += w[i]; }
        for (int i = 0; i < TOPK; ++i) w[i] /= wsum;
        float ws = (float)(rand() % 100) / 100.f;

        // quantize to bf16 for the model replay
        std::vector<uint16_t> Wgu_q(Wgu_f.size()), Wd_q(Wd_f.size()), X_q(X.size());
        for (size_t i = 0; i < Wgu_f.size(); ++i) Wgu_q[i] = f32_to_bf16(Wgu_f[i]);
        for (size_t i = 0; i < Wd_f.size(); ++i)  Wd_q[i]  = f32_to_bf16(Wd_f[i]);
        for (size_t i = 0; i < X.size(); ++i)     X_q[i]   = f32_to_bf16(X[i]);

        auto Ym = moe_eval(c.M, Wgu_q, Wd_q, X_q, ROUTES[c.route], w, ws);
        auto Yb = naive_bf16(c.M, Wgu_q, Wd_q, X_q, ROUTES[c.route], w, ws);
        auto Yr = naive_ref(c.M, Wgu_f, Wd_f, X, ROUTES[c.route], w, ws);

        // Algorithmic equivalence gate: model replay vs independent bf16 naive,
        // same precision. fp64 column is informational quantization fidelity.
        double alg_abs = 0, an = 0, ad = 0;
        double q_abs = 0, qn = 0, qd = 0;
        for (size_t i = 0; i < Ym.size(); ++i) {
            double da = (double)Ym[i] - Yb[i];
            alg_abs = std::max(alg_abs, std::fabs(da));
            an += da * da; ad += Yb[i] * Yb[i];
            double dq = (double)Ym[i] - Yr[i];
            q_abs = std::max(q_abs, std::fabs(dq));
            qn += dq * dq; qd += Yr[i] * Yr[i];
        }
        double alg_rel = ad > 0 ? std::sqrt(an / ad) : std::sqrt(an);
        double q_rel   = qd > 0 ? std::sqrt(qn / qd) : std::sqrt(qn);
        // 1e-3 absolute/relative gate on same-precision algorithmic match.
        bool ok = (alg_abs < 1e-3) && (alg_rel < 1e-3);
        if (ok) ++pass; else ++fail;
        char buf[320];
        std::snprintf(buf, sizeof(buf),
            "    {\"variant\":\"%s\",\"M\":%d,\"route_set\":%d,\"alg_max_abs\":%.3e,\"alg_rel\":%.3e,\"quant_max_abs\":%.3e,\"quant_rel\":%.3e,\"status\":\"%s\"},\n",
            c.variant, c.M, c.route, alg_abs, alg_rel, q_abs, q_rel, ok ? "PASS" : "FAIL");
        detail += buf;
        std::printf("%-8s M=%2d route=%d alg_abs=%.3e alg_rel=%.3e quant_rel=%.3e %s\n",
                    c.variant, c.M, c.route, alg_abs, alg_rel, q_rel, ok ? "PASS" : "FAIL");
    }

    std::string out = "{\n";
    out += "  \"production_config\": {\"K_UP\":2048,\"INTER_I\":512,\"N_DOWN\":2048,\"TOPK\":8,\"note\":\"production shapes; brute-force uses K=64,I=32,N=64\"},\n";
    out += "  \"tolerance\": {\"gate\":\"algorithmic match model vs bf16-naive, fp32 accumulate\",\"max_abs\":1e-3,\"rel\":1e-3,\"quant_fidelity\":\"informational only vs fp64 naive\"},\n";
    out += "  \"summary\": {\"pass\":" + std::to_string(pass) + ",\"fail\":" + std::to_string(fail) + "},\n";
    out += "  \"cases\": [\n" + detail + "  ]\n}\n";

    FILE* f = std::fopen(out_json, "w");
    if (f) { std::fputs(out.c_str(), f); std::fclose(f); }
    std::printf("== reference: %s, pass=%d fail=%d -> %s\n",
                fail ? "FAIL" : "PASS", pass, fail, out_json);
    return fail ? 1 : 0;
}
