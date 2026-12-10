// MTP (B13): greedy speculative verification, gfx936.
//
// This is the MTP-specific acceptance control flow: propose N draft tokens,
// verify each against the target argmax, accept the longest matching prefix,
// and emit the bonus token only when the whole draft matched. The draft
// fc_embedding / fc_hidden projections are generic linears covered by
// BoltOPs and are intentionally not re-implemented here.
//
// Evidence: t_n5_spec_accept_diff.py:122-140 (ref_greedy); bonus iff fully
// accepted rejection_greedy_sample_kernel:774-780.
//
// Precision contract: verification is integer control flow; there is no
// low-precision matmul in this kernel.
#include <hip/hip_runtime.h>
#include <stdint.h>

// One block per request. Thread 0 walks the draft prefix; accepted count and
// the emitted token row are written back for the host-side acceptance-rate
// bookkeeping.
__global__ void mtp_verify_greedy_kernel(
        const int32_t* __restrict__ draft,      // [N] flat
        const int32_t* __restrict__ cu,        // [B] cumulative draft lengths
        const int32_t* __restrict__ targ,      // [N] target argmax per draft pos
        const int32_t* __restrict__ bonus,     // [B] bonus token candidate
        const bool*    __restrict__ is_greedy, // [B]
        int32_t* __restrict__ out,             // [B, max_spec_len+1]
        int32_t* __restrict__ accepted,         // [B] accepted prefix length
        int B, int max_spec_len) {
    const int r = blockIdx.x;
    if (!is_greedy[r]) return;

    const int start = (r == 0) ? 0 : cu[r - 1];
    const int n = cu[r] - start;

    int acc = 0;
    bool rejected = false;
    for (int p = 0; p < n; ++p) {
        const int32_t t = targ[start + p];
        out[r * (max_spec_len + 1) + p] = t;  // recovered target token
        if (!rejected && draft[start + p] != t) rejected = true;
        if (!rejected) ++acc;
    }
    accepted[r] = acc;
    if (!rejected && n <= max_spec_len) {
        out[r * (max_spec_len + 1) + n] = bonus[r];
    }
}
