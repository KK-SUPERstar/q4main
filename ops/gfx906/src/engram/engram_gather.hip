// Engram (B12): n-gram hash index + embedding gather, gfx936 (offload-arch
// gfx936:sramecc+:xnack-).
//
// Scope: BoltOPs covers generic embedding/gather kernels; this file is the
// Qwen4-specific n-gram hash index that maps a suffix of token ids to a PLE
// table bucket, plus the row gather over that bucket.
//
// Precision contract: table arrives as __hip_bfloat16; the hash is integer;
// any numeric path accumulates in fp32. No fast-math, BF16 is not silently
// downgraded to FP16.
//
// UVA / cpu_offload boundary (see acceptance/reports/engram_mtp_ple_audit.md):
//   This kernel dereferences ONLY a device-resident pointer. On HCU there is
//   no UVA, so the pinned-host offloaded table is never handed to the kernel
//   as a device pointer. The offload path gathers on the host and prefetches
//   a working buffer H2D; the kernel reads that buffer.
//
// Evidence: hash layout ngram_embedding_nv.py:44-139; hash body
// ple_ops.py:65-113; offload/UVA gate ngram_embedding.py:430-444.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

// One thread per (token, head). Computes the n-gram bucket id.
// ``mixed`` is carried in uint64 so 64-bit overflow wraps like torch int64
// instead of hitting signed-overflow UB.
__global__ void engram_hash_idx_kernel(
        const int64_t* __restrict__ ids,      // [T]
        const int64_t* __restrict__ qsl,      // [R+1]
        const int64_t* __restrict__ ctx,      // [R, ctx_len]
        const int64_t* __restrict__ mult,     // [ngram_size]
        const int64_t* __restrict__ sizes,    // [H]
        const int64_t* __restrict__ offsets,  // [H]
        int64_t* __restrict__ out,            // [T, H]
        int T, int R, int ctx_len, int heads, int hpn, int64_t eos) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * heads) return;
    const int t = idx / heads;
    const int g = idx % heads;

    int req = 0;
    while (req < R - 1 && qsl[req + 1] <= t) ++req;
    const int rs = (int)qsl[req];
    const int cp = t - rs;
    const int order = g / hpn + 2;

    uint64_t mixed = (uint64_t)ids[t] * (uint64_t)mult[0];
    bool crossed = false;
    for (int shift = 1; shift <= ctx_len; ++shift) {
        int64_t cand;
        if (cp >= shift) {
            cand = ids[rs + cp - shift];
        } else {
            const int col = ctx_len - shift + cp;
            cand = (col >= 0 && col < ctx_len) ? ctx[req * ctx_len + col] : 0;
        }
        if (crossed) cand = eos;
        if (cand == eos) crossed = true;
        if (order > shift) {
            mixed ^= (uint64_t)cand * (uint64_t)mult[shift];
        }
    }
    int64_t rem = (int64_t)(mixed % (uint64_t)sizes[g]);
    if (rem < 0) rem += sizes[g];
    out[idx] = rem + offsets[g];
}

// One warp-block per flattened (token, head). Lanes stride over the embedding
// dim so adjacent lanes read adjacent bf16 words (coalesced gather). Rows
// outside the local TP shard map to a zero row.
__global__ void engram_gather_kernel(
        const __hip_bfloat16* __restrict__ table,  // [rows, D] device resident
        const int64_t* __restrict__ ids,           // [TH]
        __hip_bfloat16* __restrict__ out,          // [TH, D]
        int rows, int D, int64_t vocab_start, int64_t vocab_end) {
    const int th = blockIdx.x;
    const int64_t row = ids[th];
    const bool in_range = row >= vocab_start && row < vocab_end;
    const int64_t local = in_range ? row - vocab_start : 0;
    const int lane = threadIdx.x;
    for (int d = lane; d < D; d += blockDim.x) {
        __hip_bfloat16 v = in_range ? table[local * D + d]
                                    : __float2bfloat16(0.f);
        out[th * D + d] = v;
    }
}
