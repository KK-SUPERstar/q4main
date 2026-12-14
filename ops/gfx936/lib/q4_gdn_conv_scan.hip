// q4_gdn_conv_scan.hip — GDN decode：causal conv1d(W=4) + delta-rule scan + Q/K history commit
//
// 语义严格对齐生产（vllm/third_party/flash_linear_attention/ops/fused_recurrent.py::
// fused_recurrent_gated_delta_rule_packed_decode_kernel + mamba causal_conv1d_update）：
//   布局  mixed_qkv 每 token 一行 conv_dim = [q(H*K) | k(H*K) | v(HV*V)]
//         S[hv][V][K]  行 = v，列 = k（生产 kv_cache 原生布局，不可转置）
//   x = a + dt_bias; softplus(x) = x <= 20 ? log(1+exp(x)) : x
//   g = -exp(A_log)*softplus(x); beta = sigmoid(b)
//   q,k 各在 K 维 L2 归一(+1e-6)，q *= scale = K^-0.5
//   h *= exp(g); v' = (v - h·k)·beta; h += v'⊗k; o = h·q
//   conv_state 每步回写最后 3 个输入（INPLACE_FINAL_STATE，供 spec decode 回滚）
//
// 线程布局（v1 资源事故后的定版）
//   v1：128 线程、每线程常驻整行 128 float → 实测 VGPR 256 打满 + private 256~260 B，
//       寄存器溢出，不可接线，已废弃（审计数字留档）。
//   本版：512 线程 = 128 个 v 行 × 4 个 k 段，每线程常驻 32 float，kv/o 在 quad 内
//       两次 __shfl_xor 合并；实测 VGPR 128、LDS 1280 B、scratch 访问 0 条。
//   行内 4 线程 tid 连续（tid = row*4 + sub），保证在同一 wave 内。
//
// dtype：模板 TIN（mixed_qkv / a / b / conv_w / conv_b / y）、TCS（conv_state）。
//   生产 bf16 路径为 (bf16,bf16) 或 (bf16,fp32)；S、A_log、dt_bias 恒为 fp32。
//   内部全部 fp32 计算，只在读入与写出做 bf16 RNE 转换（不提前降精度）。
#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

namespace q4gdncs {

template <class T>
__device__ __forceinline__ float ld(T x) {
  return float(x);
}

template <class T>
__device__ __forceinline__ void st(T* p, float v) {
  *p = T(v);
}

__device__ __forceinline__ float silu_f(float x) { return x / (1.f + __expf(-x)); }

__device__ __forceinline__ float softplus_prod(float x) {
  return (x <= 20.f) ? logf(1.f + __expf(x)) : x;
}

constexpr int K = 128;   // head_k_dim
constexpr int V = 128;   // head_v_dim
constexpr int NSEG = 4;  // 每行分几段
constexpr int SEG = K / NSEG;

template <class TIN, class TCS, int VPERK>
__global__ __launch_bounds__(V * NSEG, 1)
void gdn_conv_scan_k(float* __restrict__ S, const TIN* __restrict__ qkv,
                     TCS* __restrict__ conv_state, const TIN* __restrict__ conv_w,
                     const TIN* __restrict__ conv_b, const TIN* __restrict__ a,
                     const TIN* __restrict__ b, const float* __restrict__ A_log,
                     const float* __restrict__ dt_bias, TIN* __restrict__ y, int T,
                     int HV, int key_dim, float scale, const int* __restrict__ slot_index,
                     int conv_slot_stride, int ssm_slot_stride, int num_slots) {
  const int slot = slot_index ? slot_index[0] : 0;
  if (slot < 0 || slot >= num_slots) return;
  S += (size_t)slot * ssm_slot_stride;
  conv_state += (size_t)slot * conv_slot_stride;
  const int h = blockIdx.x;     // v head
  const int tid = threadIdx.x;  // 0..511
  const int row = tid >> 2;     // v 行 0..127
  const int sub = tid & 3;      // k 段 0..3
  const int k0 = sub * SEG;
  const int kh = h / VPERK;     // key head
  const int conv_dim = 2 * key_dim + HV * V;

  const int cq = kh * K + tid;            // q 通道（仅 tid<128 使用）
  const int ck = key_dim + kh * K + tid;  // k 通道（仅 tid<128 使用）
  const int cv = 2 * key_dim + h * V + row;

  __shared__ float lq[K], lk[K];
  __shared__ float red[2][32];

  float wv[4], hv[3];
#pragma unroll
  for (int i = 0; i < 4; ++i) wv[i] = ld(conv_w[(size_t)cv * 4 + i]);
#pragma unroll
  for (int i = 0; i < 3; ++i) hv[i] = ld(conv_state[(size_t)cv * 3 + i]);
  const float bv = conv_b ? ld(conv_b[cv]) : 0.f;

  const bool qk_owner = (tid < K);
  float wq[4], wk[4], hq[3], hk[3], bq = 0.f, bk = 0.f;
  if (qk_owner) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      wq[i] = ld(conv_w[(size_t)cq * 4 + i]);
      wk[i] = ld(conv_w[(size_t)ck * 4 + i]);
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      hq[i] = ld(conv_state[(size_t)cq * 3 + i]);
      hk[i] = ld(conv_state[(size_t)ck * 3 + i]);
    }
    bq = conv_b ? ld(conv_b[cq]) : 0.f;
    bk = conv_b ? ld(conv_b[ck]) : 0.f;
  }

  const float gA = -__expf(A_log[h]);
  const float dtb = dt_bias[h];
  float* srow = S + ((size_t)h * V + row) * K + k0;

  float hs[SEG];
#pragma unroll
  for (int i = 0; i < SEG; ++i) hs[i] = srow[i];

  const bool write_conv = (sub == 0);

  for (int t = 0; t < T; ++t) {
    const TIN* rowp = qkv + (size_t)t * conv_dim;

    // 1) v 通道 conv + SiLU（4 个 sub 线程同值，只 sub==0 回写）
    const float inv = ld(rowp[cv]);
    float xv = hv[0] * wv[0] + hv[1] * wv[1] + hv[2] * wv[2] + inv * wv[3] + bv;
    hv[0] = hv[1]; hv[1] = hv[2]; hv[2] = inv;
    xv = silu_f(xv);

    // 2) q/k conv + SiLU + L2 归一（仅 tid<128）
    float xq = 0.f, xk = 0.f;
    if (qk_owner) {
      const float inq = ld(rowp[cq]), ink = ld(rowp[ck]);
      xq = hq[0] * wq[0] + hq[1] * wq[1] + hq[2] * wq[2] + inq * wq[3] + bq;
      xk = hk[0] * wk[0] + hk[1] * wk[1] + hk[2] * wk[2] + ink * wk[3] + bk;
      hq[0] = hq[1]; hq[1] = hq[2]; hq[2] = inq;
      hk[0] = hk[1]; hk[1] = hk[2]; hk[2] = ink;
      xq = silu_f(xq); xk = silu_f(xk);

      float sq = xq * xq, sk = xk * xk;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor(sq, off, 32);
        sk += __shfl_xor(sk, off, 32);
      }
      const int lane = tid & 31, warp = tid >> 5;
      if (lane == 0) { red[0][warp] = sq; red[1][warp] = sk; }
    }
    __syncthreads();
    if (qk_owner) {
      float nq2 = 0.f, nk2 = 0.f;
#pragma unroll
      for (int w = 0; w < 4; ++w) { nq2 += red[0][w]; nk2 += red[1][w]; }
      lq[tid] = xq * scale / sqrtf(nq2 + 1e-6f);
      lk[tid] = xk / sqrtf(nk2 + 1e-6f);

    }
    if (write_conv) {
#pragma unroll
      for (int i = 0; i < 3; ++i) st(&conv_state[(size_t)cv * 3 + i], hv[i]);
    }
    __syncthreads();  // lq/lk 就绪

    // 3) 门控
    const float xa = ld(a[(size_t)t * HV + h]) + dtb;
    const float decay = __expf(gA * softplus_prod(xa));
    const float beta = 1.f / (1.f + __expf(-ld(b[(size_t)t * HV + h])));

    // 4) 递推：本线程 32 个 k，kv/o 在 quad 内合并
#pragma unroll
    for (int i = 0; i < SEG; ++i) hs[i] *= decay;
    float kv = 0.f;
#pragma unroll
    for (int i = 0; i < SEG; ++i) kv = fmaf(hs[i], lk[k0 + i], kv);
    kv += __shfl_xor(kv, 1);
    kv += __shfl_xor(kv, 2);
    const float dd = (xv - kv) * beta;
    float o = 0.f;
#pragma unroll
    for (int i = 0; i < SEG; ++i) {
      hs[i] = fmaf(dd, lk[k0 + i], hs[i]);
      o = fmaf(hs[i], lq[k0 + i], o);
    }
    o += __shfl_xor(o, 1);
    o += __shfl_xor(o, 2);
    if (sub == 0) st(&y[((size_t)t * HV + h) * V + row], o);
    __syncthreads();  // lq/lk 下一步被覆盖
  }

#pragma unroll
  for (int i = 0; i < SEG; ++i) srow[i] = hs[i];
}

// Q/K history is shared by V-head blocks. Commit it after every reader
// has finished, in the same stream. V history already has one writer.
template <class TIN, class TCS>
__global__ void commit_qk_history(const TIN* qkv, TCS* history, int T,
                                  int channels, int conv_dim,
                                  const int* __restrict__ slot_index,
                                  int conv_slot_stride, int num_slots) {
  const int slot = slot_index ? slot_index[0] : 0;
  if (slot < 0 || slot >= num_slots) return;
  history += (size_t)slot * conv_slot_stride;
  const int channel = blockIdx.x * blockDim.x + threadIdx.x;
  if (channel >= channels) return;
  TCS* dst = history + (size_t)channel * 3;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int source = T - 3 + i;
    if (source < 0) {
      dst[i] = dst[source + 3];
    } else {
      st(&dst[i], ld(qkv[(size_t)source * conv_dim + channel]));
    }
  }
}

template <class TIN, class TCS>
int launch(void* S, const void* qkv, void* conv_state, const void* conv_w,
           const void* conv_b, const void* a, const void* b, const void* A_log,
           const void* dt_bias, void* y, int T, int HV, int Hk, int conv_dim, float scale,
           hipStream_t st, const int* slot_index = nullptr, int conv_slot_stride = 0,
           int ssm_slot_stride = 0, int num_slots = 1) {
  const int key_dim = Hk * 128;
  const int vpk = HV / Hk;
  dim3 grid((unsigned)HV), blk(128 * NSEG);
  if (vpk == 2) {
    gdn_conv_scan_k<TIN, TCS, 2><<<grid, blk, 0, st>>>(
        (float*)S, (const TIN*)qkv, (TCS*)conv_state, (const TIN*)conv_w,
        (const TIN*)conv_b, (const TIN*)a, (const TIN*)b, (const float*)A_log,
        (const float*)dt_bias, (TIN*)y, T, HV, key_dim, scale,
        slot_index, conv_slot_stride, ssm_slot_stride, num_slots);
  } else {
    gdn_conv_scan_k<TIN, TCS, 1><<<grid, blk, 0, st>>>(
        (float*)S, (const TIN*)qkv, (TCS*)conv_state, (const TIN*)conv_w,
        (const TIN*)conv_b, (const TIN*)a, (const TIN*)b, (const float*)A_log,
        (const float*)dt_bias, (TIN*)y, T, HV, key_dim, scale,
        slot_index, conv_slot_stride, ssm_slot_stride, num_slots);
  }
  const hipError_t scan_error = hipGetLastError();
  if (scan_error != hipSuccess) return (int)scan_error;
  constexpr int block_size = 256;
  const int channels = 2 * key_dim;
  commit_qk_history<TIN, TCS><<<(channels + block_size - 1) / block_size,
                                 block_size, 0, st>>>(
      (const TIN*)qkv, (TCS*)conv_state, T, channels, conv_dim,
      slot_index, conv_slot_stride, num_slots);
  return (int)hipGetLastError();
}

}  // namespace q4gdncs

extern "C" {

// -4 = 形状不支持（调用方回退生产路径）；0 = 已下发；>0 = hipGetLastError
static int q4_gdn_cs_check(int HV, int Hk, int head_dim, int conv_dim, int T) {
  if (head_dim != 128 || HV < 1 || Hk < 1 || HV % Hk || T < 1) return -4;
  if (conv_dim != 2 * Hk * 128 + HV * 128) return -4;
  const int vpk = HV / Hk;
  if (vpk != 1 && vpk != 2) return -4;
  return 0;
}

// mixed_qkv / conv_state 均 bf16（生产 KV cache 默认）
int q4_gdn_conv_scan_bb(void* S, const void* qkv, void* conv_state, const void* conv_w,
                        const void* conv_b, const void* a, const void* b,
                        const void* A_log, const void* dt_bias, void* y, int T, int HV,
                        int Hk, int head_dim, int conv_dim, float scale, hipStream_t st) {
  const int rc = q4_gdn_cs_check(HV, Hk, head_dim, conv_dim, T);
  if (rc) return rc;
  return q4gdncs::launch<hip_bfloat16, hip_bfloat16>(
      S, qkv, conv_state, conv_w, conv_b, a, b, A_log, dt_bias, y, T, HV, Hk, conv_dim,
      scale, st);
}

// bf16 输入 + fp32 conv_state
int q4_gdn_conv_scan_bf(void* S, const void* qkv, void* conv_state, const void* conv_w,
                        const void* conv_b, const void* a, const void* b,
                        const void* A_log, const void* dt_bias, void* y, int T, int HV,
                        int Hk, int head_dim, int conv_dim, float scale, hipStream_t st) {
  const int rc = q4_gdn_cs_check(HV, Hk, head_dim, conv_dim, T);
  if (rc) return rc;
  return q4gdncs::launch<hip_bfloat16, float>(S, qkv, conv_state, conv_w, conv_b, a, b,
                                                A_log, dt_bias, y, T, HV, Hk, conv_dim,
                                                scale, st);
}

// Device-resident slot selection for graph capture/replay. Strides are in elements.
// Invalid slots leave all states/output untouched; caller must provide a valid index.
int q4_gdn_conv_scan_indexed_bf(void* S, const void* qkv, void* conv_state,
                                const void* conv_w, const void* conv_b,
                                const void* a, const void* b, const void* A_log,
                                const void* dt_bias, void* y, const int* slot_index,
                                int conv_slot_stride, int ssm_slot_stride, int num_slots,
                                int T, int HV, int Hk, int head_dim, int conv_dim,
                                float scale, hipStream_t st) {
  const int rc = q4_gdn_cs_check(HV, Hk, head_dim, conv_dim, T);
  if (rc) return rc;
  if (!slot_index || conv_slot_stride < conv_dim * 3 ||
      ssm_slot_stride < HV * 128 * 128 || num_slots < 1) return -4;
  return q4gdncs::launch<hip_bfloat16, float>(S, qkv, conv_state, conv_w, conv_b,
      a, b, A_log, dt_bias, y, T, HV, Hk, conv_dim, scale, st, slot_index,
      conv_slot_stride, ssm_slot_stride, num_slots);
}

// 全 fp32（CPU 差分 / 单测）
int q4_gdn_conv_scan_ff(void* S, const void* qkv, void* conv_state, const void* conv_w,
                        const void* conv_b, const void* a, const void* b,
                        const void* A_log, const void* dt_bias, void* y, int T, int HV,
                        int Hk, int head_dim, int conv_dim, float scale, hipStream_t st) {
  const int rc = q4_gdn_cs_check(HV, Hk, head_dim, conv_dim, T);
  if (rc) return rc;
  return q4gdncs::launch<float, float>(S, qkv, conv_state, conv_w, conv_b, a, b, A_log,
                                       dt_bias, y, T, HV, Hk, conv_dim, scale, st);
}

}  // extern "C"
