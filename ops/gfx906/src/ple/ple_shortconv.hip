// PLE: gated grouped-norm output + dilated depthwise short convolution,
// gfx936. The kv_proj / value_proj GEMMs are generic linears (BoltOPs) and
// are not re-implemented here; this file covers the PLE-specific gate and the
// dilated depthwise conv that follow those projections.
//
// Evidence:
//   gate  ple_ops.py:213-235  grouped RMSNorm (1+w), d/sqrt(H),
//         g = sigmoid(sign(d)*sqrt(max(|d|,1e-6))), gated = g*value;
//         normed = grouped RMSNorm(gated) for the conv.
//   conv  ple_ops.py:411-441  tap h = j + dilation*k, history vs input,
//         acc = sum_k w[c,k]*tap, SiLU, residual eager boundary.
//
// Precision contract: __hip_bfloat16 in/out, fp32 accumulation throughout.
// No fast-math; no BF16->FP16 downgrade.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

// Block per (token, group); blockDim.x = head. Lane h owns one head slot.
__global__ void ple_gate_kernel(
        const __hip_bfloat16* __restrict__ key,    // [T, C]
        const __hip_bfloat16* __restrict__ value,  // [T, head] broadcast
        const __hip_bfloat16* __restrict__ hidden, // [T, C]
        const __hip_bfloat16* __restrict__ nk,      // [C]
        const __hip_bfloat16* __restrict__ nq,      // [C]
        const __hip_bfloat16* __restrict__ ncw,     // [C]
        __hip_bfloat16* __restrict__ gated,         // [T, C]
        __hip_bfloat16* __restrict__ normed,        // [T, C]
        int T, int C, int head, float eps) {
    // Block-per-group reduction scratch; real PLE head = 2048 slots.
    __shared__ float s_red[2048];
    const int t = blockIdx.y;
    const int s = blockIdx.x;
    const int lane = threadIdx.x;
    const int HC = C / head;
    const int off = s * head + lane;

    const float k = __bfloat162float(key[t * C + off]);
    const float q = __bfloat162float(hidden[t * C + off]);
    const float v = __bfloat162float(value[t * head + lane]);
    const float ak = 1.f + __bfloat162float(nk[off]);
    const float aq = 1.f + __bfloat162float(nq[off]);

    // grouped RMSNorm of key and query.
    float ks = k * k, qs = q * q;
    __syncthreads();
    s_red[lane] = ks;
    __syncthreads();
    // simple warp/block reduce over head lanes
    for (int stride = head / 2; stride > 0; stride >>= 1) {
        if (lane < stride) s_red[lane] += s_red[lane + stride];
        __syncthreads();
    }
    const float k_mean = s_red[0] / head;
    s_red[lane] = qs;
    __syncthreads();
    for (int stride = head / 2; stride > 0; stride >>= 1) {
        if (lane < stride) s_red[lane] += s_red[lane + stride];
        __syncthreads();
    }
    const float q_mean = s_red[0] / head;

    const float kn = k * (1.f / sqrtf(k_mean + eps)) * ak;
    const float qn = q * (1.f / sqrtf(q_mean + eps)) * aq;

    s_red[lane] = kn * qn;
    __syncthreads();
    for (int stride = head / 2; stride > 0; stride >>= 1) {
        if (lane < stride) s_red[lane] += s_red[lane + stride];
        __syncthreads();
    }
    const float dot = s_red[0] / sqrtf((float)head);
    const float sign = (dot > 0.f) ? 1.f : (dot < 0.f ? -1.f : 0.f);
    const float g = 1.f / (1.f + expf(-sign * sqrtf(fmaxf(fabsf(dot), 1e-6f))));

    const float gt = g * v;
    gated[t * C + off] = __float2bfloat16(gt);

    // grouped RMSNorm of the gated output for the convolution.
    s_red[lane] = gt * gt;
    __syncthreads();
    for (int stride = head / 2; stride > 0; stride >>= 1) {
        if (lane < stride) s_red[lane] += s_red[lane + stride];
        __syncthreads();
    }
    const float g_mean = s_red[0] / head;
    const float anc = 1.f + __bfloat162float(ncw[off]);
    normed[t * C + off] = __float2bfloat16(gt * (1.f / sqrtf(g_mean + eps)) * anc);
    (void)HC;
}

// One thread per (token, channel). Dilated depthwise conv over the K taps.
// History taps read ``state[c, h]``; current taps read ``x[h - state_len, c]``.
__global__ void ple_conv_dw_kernel(
        const __hip_bfloat16* __restrict__ x,          // [T, C]
        const __hip_bfloat16* __restrict__ residual,  // [T, C]
        const __hip_bfloat16* __restrict__ w,          // [C, K]
        const __hip_bfloat16* __restrict__ state,      // [C, state_len]
        __hip_bfloat16* __restrict__ out,              // [T, C]
        int T, int C, int K, int dilation, int state_len) {
    const int tc = blockIdx.x * blockDim.x + threadIdx.x;
    if (tc >= T * C) return;
    const int j = tc / C;
    const int c = tc % C;

    float acc = 0.f;
    for (int k = 0; k < K; ++k) {
        const int h = j + dilation * k;
        float tap;
        if (h <= state_len - 1) {
            tap = __bfloat162float(state[c * state_len + h]);
        } else {
            tap = __bfloat162float(x[(h - state_len) * C + c]);
        }
        acc += __bfloat162float(w[c * K + k]) * tap;
    }
    const float conv = acc / (1.f + expf(-acc));  // SiLU
    const float row = __bfloat162float(residual[j * C + c]) + conv;
    out[tc] = __float2bfloat16(row);
}
