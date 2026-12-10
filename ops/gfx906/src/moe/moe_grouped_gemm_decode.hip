// =============================================================================
// moe_grouped_gemm_decode.hip  --  M<64 decode MoE path, M=2..64 grouped GEMM.
//
// Scope boundary (agreed with the main agent, commit f683cd2):
//   * M>=64 matrix tiles: gemm_dumma_candidates.hip (DUMMA v_mmac c00..c15).
//   * THIS file: the small-M decode slice with several tokens in one batch.
//
// Design orientation (one sentence): bandwidth-bound vectorized FMA, all top-8
// routed experts + shared expert served from a single kernel launch; a 16x16x16
// matrix core is NOT issued for M<16, and near M=64 it is left as an explicitly
// guarded optional path (Q4_ENABLE_GROUP_MMA) rather than forced in.
//
// Routing gather -- the decode/prefill difference (called out on purpose):
//   Prefill keeps tokens in their original [M,K] layout and gathers weights per
//   expert. Decode grouped MoE instead gathers the *tokens* first: the upper
//   layer produces a grouped buffer X[E][MAXM][K] where expert e owns its slice
//   of routed tokens, plus route_ids[TOPK] / route_w[TOPK]. This kernel consumes
//   that grouped layout directly; the index gather (expert select + token pull)
//   lives upstream and is the structural difference from the prefill GEMM path.
//
// Production shapes: top-K=8 (+shared); gate+up K=2048 -> 2*512; down 512->2048.
// bf16 weights/input, fp32 accumulate. Offline-compiled only; no DCU run here.
// =============================================================================

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

namespace q4moe_g {

constexpr int K_UP    = 2048;
constexpr int INTER_I = 512;
constexpr int N_DOWN  = 2048;
constexpr int TOPK    = 8;

__device__ __forceinline__ float silu(float v) { return v / (1.f + __expf(-v)); }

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

// Grouped decode GEMM. One CTA per expert slot; tokens of that expert are
// processed one at a time (activation stays in LDS, no large M*I scratch).
// Template MAXM is the padded token capacity; runtime M <= MAXM.
template <int MAXM>
__global__ __launch_bounds__(256) void moe_grouped_gemm_decode_kernel(
        const __hip_bfloat16* __restrict__ Wgu,    // [E, 2I, K_UP]
        const __hip_bfloat16* __restrict__ Wd,     // [E, N_DOWN, I]
        const __hip_bfloat16* __restrict__ X,      // [E, MAXM, K_UP] grouped
        const int* __restrict__ route_ids,         // [TOPK]
        const float* __restrict__ route_w,         // [TOPK]
        const __hip_bfloat16* __restrict__ Wgu_s,
        const __hip_bfloat16* __restrict__ Wd_s,
        const float shared_w,
        float* __restrict__ Y,                     // [MAXM, N_DOWN] weighted sum
        const int M) {
    const int tid  = threadIdx.x;
    const int slot = blockIdx.x;
    const bool routed = (slot < TOPK);
    const int  e    = routed ? route_ids[slot] : 0;
    const float wt  = routed ? route_w[slot] : shared_w;

    const __hip_bfloat16* Wgu_slot = routed ? Wgu + (size_t)e * (2 * INTER_I) * K_UP
                                            : Wgu_s;
    const __hip_bfloat16* Wd_slot  = routed ? Wd  + (size_t)e * N_DOWN * INTER_I
                                            : Wd_s;
    // Grouped token rows for this expert slot.
    const __hip_bfloat16* X_slot = X + (size_t)e * MAXM * K_UP;

    __shared__ float s_gate[INTER_I];
    __shared__ float s_up[INTER_I];
    __shared__ float s_act[INTER_I];

    for (int m = 0; m < M; ++m) {
        const __hip_bfloat16* xm = X_slot + (size_t)m * K_UP;

        // gate+up row-per-thread, vectorized K stream.
        for (int n = tid; n < 2 * INTER_I; n += blockDim.x) {
            const uint4* wr = reinterpret_cast<const uint4*>(Wgu_slot + (size_t)n * K_UP);
            const uint4* xr = reinterpret_cast<const uint4*>(xm);
            float acc = 0.f;
            for (int i = tid; i < K_UP / 8; i += blockDim.x) acc += dot8_bf16(wr[i], xr[i]);
            acc = warp_sum(acc);
            if ((tid & 31) == 0) {
                if (n < INTER_I) s_gate[n] = acc; else s_up[n - INTER_I] = acc;
            }
        }
        __syncthreads();
        for (int i = tid; i < INTER_I; i += blockDim.x)
            s_act[i] = silu(s_gate[i]) * s_up[i];
        __syncthreads();

        // down row-per-thread; weighted partial accumulated globally.
        for (int n = tid; n < N_DOWN; n += blockDim.x) {
            const uint4* wr = reinterpret_cast<const uint4*>(Wd_slot + (size_t)n * INTER_I);
            float acc = 0.f;
            for (int i = tid; i < INTER_I / 8; i += blockDim.x)
                acc += dot8_bf16_act(wr[i], &s_act[i * 8]);
            acc = warp_sum(acc);
            if ((tid & 31) == 0) atomicAdd(Y + (size_t)m * N_DOWN + n, wt * acc);
        }
        __syncthreads();
    }
}

}  // namespace q4moe_g

// ---- Candidate dispatch stubs (registry-compatible with f683cd2) -----------
// d00..d03: FMA grouped decode, padded token capacity 8/16/32/64.
// Same extern "C" shape convention as q4_gemm_dumma_cNN; the real-device autotune
// driver can reuse the main agent's registry loader unchanged.
extern "C" int q4_moe_grouped_d00(const void* Wgu, const void* Wd, const void* X,
                                  const int* ids, const float* w,
                                  const void* Wgu_s, const void* Wd_s, float w_s,
                                  void* Y, int M, hipStream_t stream) {
    q4moe_g::moe_grouped_gemm_decode_kernel<8><<<q4moe_g::TOPK + 1, 256, 0, stream>>>(
        (const __hip_bfloat16*)Wgu, (const __hip_bfloat16*)Wd,
        (const __hip_bfloat16*)X, ids, w,
        (const __hip_bfloat16*)Wgu_s, (const __hip_bfloat16*)Wd_s, w_s,
        (float*)Y, M);
    return 0;
}
extern "C" int q4_moe_grouped_d01(const void* Wgu, const void* Wd, const void* X,
                                  const int* ids, const float* w,
                                  const void* Wgu_s, const void* Wd_s, float w_s,
                                  void* Y, int M, hipStream_t stream) {
    q4moe_g::moe_grouped_gemm_decode_kernel<16><<<q4moe_g::TOPK + 1, 256, 0, stream>>>(
        (const __hip_bfloat16*)Wgu, (const __hip_bfloat16*)Wd,
        (const __hip_bfloat16*)X, ids, w,
        (const __hip_bfloat16*)Wgu_s, (const __hip_bfloat16*)Wd_s, w_s,
        (float*)Y, M);
    return 0;
}
extern "C" int q4_moe_grouped_d02(const void* Wgu, const void* Wd, const void* X,
                                  const int* ids, const float* w,
                                  const void* Wgu_s, const void* Wd_s, float w_s,
                                  void* Y, int M, hipStream_t stream) {
    q4moe_g::moe_grouped_gemm_decode_kernel<32><<<q4moe_g::TOPK + 1, 256, 0, stream>>>(
        (const __hip_bfloat16*)Wgu, (const __hip_bfloat16*)Wd,
        (const __hip_bfloat16*)X, ids, w,
        (const __hip_bfloat16*)Wgu_s, (const __hip_bfloat16*)Wd_s, w_s,
        (float*)Y, M);
    return 0;
}
extern "C" int q4_moe_grouped_d03(const void* Wgu, const void* Wd, const void* X,
                                  const int* ids, const float* w,
                                  const void* Wgu_s, const void* Wd_s, float w_s,
                                  void* Y, int M, hipStream_t stream) {
    q4moe_g::moe_grouped_gemm_decode_kernel<64><<<q4moe_g::TOPK + 1, 256, 0, stream>>>(
        (const __hip_bfloat16*)Wgu, (const __hip_bfloat16*)Wd,
        (const __hip_bfloat16*)X, ids, w,
        (const __hip_bfloat16*)Wgu_s, (const __hip_bfloat16*)Wd_s, w_s,
        (float*)Y, M);
    return 0;
}
