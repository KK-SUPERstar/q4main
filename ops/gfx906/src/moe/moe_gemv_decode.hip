// =============================================================================
// moe_gemv_decode.hip  --  M<64 decode MoE path, M=1 (single request) GEMV.
//
// Scope boundary (agreed with the main agent, commit f683cd2):
//   * M>=64 decode/prefill matrix tiles are covered by gemm_dumma_candidates.hip
//     (DUMMA v_mmac candidates c00..c15, minimum BM=64; M % BM != 0 falls back
//     to the FMA path).
//   * THIS file owns only the M<64 decode slice. For M=1 the correct direction
//     is a bandwidth-bound vectorized FMA kernel that collapses the per-expert
//     launches into ONE kernel launch -- NOT a small-M matrix tile.
//
// Why no matrix core here (evidence, do not re-argue):
//   BoltOPs fused_moe on gfx936, M=1 decode: the IR-level hcu.mmac count is 0
//   (the 2048-wide contraction lowers to scalar/vector v_fmac); measured only
//   ~1.4 TFLOPS at M=1 and ~2.5 TFLOPS at M=4. The decode bottleneck is HBM
//   bandwidth and kernel-launch overhead, not compute, so a 16x16x16 mmac tile
//   would not help. See acceptance/reports/decode_moe_operators.md.
//
// Production shapes (hard-coded from the deployed Qwen4 MoE config):
//   top-K = 8 routed experts (+ 1 shared expert)
//   gate+up : K=2048 (hidden) -> N=2*512 (gate rows | up rows), I=512
//   down    : K=512 (intermediate) -> N=2048 (hidden)
//   W_gu : [E, 2I, K_UP] bf16, W_d : [E, N_DOWN, I] bf16, x : [K_UP] bf16
//   Accumulation in fp32; output Y : [N_DOWN] fp32.
//
// Launch contract: the top-8 routed experts AND the shared expert are processed
// inside a single kernel launch. grid.x = TOPK + 1 (one CTA per expert slot);
// each CTA fuses gate+up -> SiLU(gate)*up -> down in LDS, then atomic-adds the
// routing-weighted partial into Y. The cross-expert reduction is the fp32
// global atomic; the host issues exactly one hipKernelLaunch.
//
// NOTE (stage discipline): HIP device code in this slice is offline-compiled
// only (no DCU allocation/run in this phase). CPU reference correctness lives
// in acceptance/checks_moe_decode/reference_moe_decode.cpp.
// =============================================================================

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

namespace q4moe {

constexpr int K_UP      = 2048;  // hidden -> intermediate contraction
constexpr int INTER_I   = 512;   // moe_intermediate_size
constexpr int N_DOWN    = 2048;  // intermediate -> hidden
constexpr int TOPK      = 8;

// ---- device helpers ---------------------------------------------------------

__device__ __forceinline__ float silu(float v) {
    return v / (1.f + __expf(-v));
}

// Dot of one 16-byte bf16 pair (8 bf16 = 4 x bf162) -> fp32 partial.
__device__ __forceinline__ float dot8_bf16(const uint4 wv, const uint4 xv) {
    const __hip_bfloat162* w2 = reinterpret_cast<const __hip_bfloat162*>(&wv);
    const __hip_bfloat162* x2 = reinterpret_cast<const __hip_bfloat162*>(&xv);
    float a = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 wf = __bfloat1622float2(w2[j]);
        const float2 xf = __bfloat1622float2(x2[j]);
        a += wf.x * xf.x + wf.y * xf.y;
    }
    return a;
}

// Dot of one 16-byte bf16 weight pair against 8 fp32 activations -> fp32 partial.
__device__ __forceinline__ float dot8_bf16_act(const uint4 wv, const float* a) {
    const __hip_bfloat162* w2 = reinterpret_cast<const __hip_bfloat162*>(&wv);
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 wf = __bfloat1622float2(w2[j]);
        acc += wf.x * a[2 * j] + wf.y * a[2 * j + 1];
    }
    return acc;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}

// ---- kernel -----------------------------------------------------------------
// One CTA per expert slot: slot < TOPK is a routed expert, slot == TOPK is the
// shared expert. All slots run from the single launch issued by the host stub.
__global__ __launch_bounds__(256) void moe_decode_gemv_kernel(
        const __hip_bfloat16* __restrict__ Wgu,    // [E, 2I, K_UP]
        const __hip_bfloat16* __restrict__ Wd,     // [E, N_DOWN, I]
        const __hip_bfloat16* __restrict__ x,      // [K_UP]
        const int* __restrict__ route_ids,         // [TOPK]
        const float* __restrict__ route_w,         // [TOPK]
        const __hip_bfloat16* __restrict__ Wgu_s,  // [2I, K_UP] shared gate+up
        const __hip_bfloat16* __restrict__ Wd_s,   // [N_DOWN, I] shared down
        const float shared_w,
        float* __restrict__ Y) {                   // [N_DOWN] zero-init, accumulated
    const int tid  = threadIdx.x;
    const int slot = blockIdx.x;
    const bool routed = (slot < TOPK);
    const int  e    = routed ? route_ids[slot] : 0;
    const float wt  = routed ? route_w[slot] : shared_w;

    const __hip_bfloat16* Wgu_slot = routed ? Wgu + (size_t)e * (2 * INTER_I) * K_UP
                                            : Wgu_s;
    const __hip_bfloat16* Wd_slot  = routed ? Wd  + (size_t)e * N_DOWN * INTER_I
                                            : Wd_s;

    __shared__ float s_gate[INTER_I];
    __shared__ float s_up[INTER_I];
    __shared__ float s_act[INTER_I];

    // Stage 1: gate+up row-per-thread dot, 128-bit vectorized K stream.
    for (int n = tid; n < 2 * INTER_I; n += blockDim.x) {
        const uint4* wr = reinterpret_cast<const uint4*>(Wgu_slot + (size_t)n * K_UP);
        const uint4* xr = reinterpret_cast<const uint4*>(x);
        float acc = 0.f;
        for (int i = tid; i < K_UP / 8; i += blockDim.x) acc += dot8_bf16(wr[i], xr[i]);
        acc = warp_sum(acc);
        if ((tid & 31) == 0) {
            if (n < INTER_I) s_gate[n] = acc; else s_up[n - INTER_I] = acc;
        }
    }
    __syncthreads();

    // Stage 2: SiLU(gate) * up -> intermediate activation, held in LDS.
    for (int i = tid; i < INTER_I; i += blockDim.x)
        s_act[i] = silu(s_gate[i]) * s_up[i];
    __syncthreads();

    // Stage 3: down row-per-thread dot; weighted partial accumulated globally.
    for (int n = tid; n < N_DOWN; n += blockDim.x) {
        const uint4* wr = reinterpret_cast<const uint4*>(Wd_slot + (size_t)n * INTER_I);
        float acc = 0.f;
        for (int i = tid; i < INTER_I / 8; i += blockDim.x)
            acc += dot8_bf16_act(wr[i], &s_act[i * 8]);
        acc = warp_sum(acc);
        if ((tid & 31) == 0) atomicAdd(Y + n, wt * acc);
    }
}

}  // namespace q4moe

// ---- Candidate dispatch stub (registry-compatible with f683cd2) -------------
// Signature mirrors q4_gemm_dumma_cNN: (A,B,C,M,N,K,stream) -> int; -1 fallback.
// d00: M=1 decode GEMV, fused top-8 + shared, single launch, vectorized FMA.
extern "C" int q4_moe_gemv_d00(const void* Wgu, const void* Wd, const void* x,
                               const int* route_ids, const float* route_w,
                               const void* Wgu_s, const void* Wd_s, float shared_w,
                               void* Y, hipStream_t stream) {
    q4moe::moe_decode_gemv_kernel<<<q4moe::TOPK + 1, 256, 0, stream>>>(
        (const __hip_bfloat16*)Wgu, (const __hip_bfloat16*)Wd,
        (const __hip_bfloat16*)x, route_ids, route_w,
        (const __hip_bfloat16*)Wgu_s, (const __hip_bfloat16*)Wd_s,
        shared_w, (float*)Y);
    return 0;
}
