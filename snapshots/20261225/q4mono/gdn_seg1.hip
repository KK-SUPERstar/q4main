// gdn_seg1.hip — Qwen4 gfx936 Monokernel 第一段（GDN layer, pre-RCCL segment）
//
// 路线：HIP/C++ Persistent Kernel（80 CTA x 512 threads, 1 CTA/CU），段内跨 CTA
// 用 arrival-counter epoch barrier 同步；段末 out_proj 只写局部和 (fp32/bf16 partial)，
// 跨卡 allreduce 仍保留为 vLLM/RCCL 边界（不下沉进 kernel）。
//
// 本段覆盖（M=1 decode，TP2 每 rank 形状，全部来自生产源码/运行时契约）：
//   S0 in_proj_qkvz : W [6144,2048] bf16  x[2048] -> qkvz [q1024|k1024|v2048|z2048]
//   S1 in_proj_ba   : W [32,2048]   bf16  -> ba   [b16|a16]
//   S2 conv1d(W=4)+SiLU+conv_state 原地更新   (4096 = 2*1024 + 16*128)
//   S3 GDN delta-rule scan（q/k L2 norm, decay/beta, state [slot,16,128,128] 原地）
//   S4 RMSNormGated(norm_before_gate=True, silu) 输出 norm_out[2048]
//   S5 out_proj 局部和（RowParallel K=2048, N=2048）-> partial[2048]
//
// 复用：GEMV 任务映射沿用 V5/splitk 思路；conv/scan 数学逐项对齐
// q4_gdn_conv_scan.hip（已验证与 fused_recurrent_gated_delta_rule_packed_decode_kernel 一致），
// 扫描阶段把每 v-head 的 128 个 v 行拆到 4 个 CTA（每行 16 线程 x 8 k），共 64 CTA。
//
// Build: hipcc --offload-arch=gfx936 -O3 -std=c++17 -shared -fPIC -o libq4gdnseg1.so gdn_seg1.hip
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>

namespace q4mono {

using bf16 = hip_bfloat16;
constexpr int NCTA = 80;
constexpr int NTHREADS = 512;
constexpr int HIDDEN = 2048;
constexpr int KEY_DIM = 1024;   // TP2: 2048 / 2
constexpr int VAL_DIM = 2048;   // TP2: 4096 / 2
constexpr int HK_LOCAL = 8;
constexpr int HV_LOCAL = 16;
constexpr int HEAD_D = 128;
constexpr int QKVZ_N = 6144;
constexpr int QKV_N = 4096;
constexpr int BA_N = 32;
constexpr int CONV_K = 4;

__device__ __forceinline__ float silu_f(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float softplus_f(float x) { return x <= 20.f ? logf(1.f + __expf(x)) : x; }

// arrival-counter epoch barrier（mono_probe 实测 1.61us @80 CTA，双缓冲数据面由调用方保证）
__device__ __forceinline__ void epoch_barrier(int* cnt, int* rel, int cta, int ncta, int round) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    int old = atomicAdd(cnt, 1);
    if (old == round * ncta - 1) {
      __threadfence();
      atomicExch(rel, round);
    } else {
      while (atomicAdd(rel, 0) < round) {}
      __threadfence();
    }
  }
  __syncthreads();
}

// 8-row/warp 的 tiled GEMV：1 warp(64 lanes) 负责 1 个输出行
__device__ __forceinline__ void gemv_bf16(const bf16* __restrict__ x,
                                          const bf16* __restrict__ W,
                                          bf16* __restrict__ out,
                                          int N, int K, int cta, int ncta, int tid) {
  const int warp = tid >> 6;
  const int lane = tid & 63;
  const int ntiles = (N + 7) >> 3;
  for (int tile = cta; tile < ntiles; tile += ncta) {
    const int row = (tile << 3) + warp;
    if (row < N) {
      const bf16* wr = W + (size_t)row * K;
      float acc = 0.f;
      for (int k = lane; k < K; k += 64) acc = fmaf(float(wr[k]), float(x[k]), acc);
      #pragma unroll
      for (int off = 32; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 64);
      if (lane == 0) out[row] = bf16(acc);
    }
  }
}

struct Params {
  const bf16* x;          // [2048]
  const bf16* w_qkvz;     // [6144,2048]
  const bf16* w_ba;       // [32,2048]
  const bf16* w_conv;     // [4096,4]
  const bf16* b_conv;     // [4096]
  const float* A_log;     // [16]  (TP2 local)
  const float* dt_bias;   // [16]
  void* conv_state;       // [slots,4096,3] fp32 or bf16
  void* ssm_state;        // [slots,16,128,128] fp32 or bf16
  const bf16* norm_w;     // [128]
  const bf16* w_out;      // [2048,2048]
  bf16* qkvz;             // [6144] scratch
  bf16* ba;               // [32]   scratch
  bf16* conv_out;         // [4096] scratch
  bf16* core_out;         // [2048] scratch (pre-norm delta output)
  bf16* norm_out;         // [2048] scratch
  bf16* out_partial;      // [2048] segment output (local partial)
  int* sync_cnt;
  int* sync_rel;
  int slot;
  int ssm_stride;         // elements per slot
  int conv_stride;        // elements per slot
  float eps;
  float scale;
  int epoch_base;
  int state_bf16;         // 1: states bf16, 0: fp32
};

template <class TCS>
__device__ __forceinline__ void gdn_body(const Params& p, int cta, int tid, TCS* cs, TCS* ss) {
  // ---- S0/S1 projections
  gemv_bf16(p.x, p.w_qkvz, p.qkvz, QKVZ_N, HIDDEN, cta, NCTA, tid);
  gemv_bf16(p.x, p.w_ba, p.ba, BA_N, HIDDEN, cta, NCTA, tid);

  epoch_barrier(p.sync_cnt, p.sync_rel, cta, NCTA, p.epoch_base + 1);

  // ---- S2 causal conv1d(W=4)+SiLU + state 更新（4096 通道，每线程 1 通道）
  const int g = cta * NTHREADS + tid;
  if (g < QKV_N) {
    const int c = g;
    float h0 = float(cs[(size_t)c * 3 + 0]);
    float h1 = float(cs[(size_t)c * 3 + 1]);
    float h2 = float(cs[(size_t)c * 3 + 2]);
    const float xin = float(p.qkvz[c]);
    float xv = h0 * float(p.w_conv[(size_t)c * 4 + 0]) +
               h1 * float(p.w_conv[(size_t)c * 4 + 1]) +
               h2 * float(p.w_conv[(size_t)c * 4 + 2]) +
               xin * float(p.w_conv[(size_t)c * 4 + 3]) + float(p.b_conv[c]);
    cs[(size_t)c * 3 + 0] = TCS(h1);
    cs[(size_t)c * 3 + 1] = TCS(h2);
    cs[(size_t)c * 3 + 2] = TCS(xin);
    p.conv_out[c] = bf16(silu_f(xv));
  }

  epoch_barrier(p.sync_cnt, p.sync_rel, cta, NCTA, p.epoch_base + 2);

  // ---- S3 GDN core：16 v-heads x 4 V-splits = 64 CTA；每 CTA 32 行 x 16 线程/行 x 8 k
  __shared__ float lq[HEAD_D], lk[HEAD_D];
  __shared__ float redq[2], redk[2];
  if (cta < HV_LOCAL * 4) {
    const int h = cta >> 2;
    const int vs = cta & 3;
    const int kh = h >> 1;  // VPERK=2
    // q/k：conv_out 已含 SiLU；再做 K 维 L2 归一 (+1e-6)，q *= scale
    if (tid < HEAD_D) {
      float qv = float(p.conv_out[kh * HEAD_D + tid]);
      float kv = float(p.conv_out[KEY_DIM + kh * HEAD_D + tid]);
      float sq = qv * qv, sk = kv * kv;
      #pragma unroll
      for (int off = 32; off > 0; off >>= 1) {
        sq += __shfl_xor(sq, off, 64);
        sk += __shfl_xor(sk, off, 64);
      }
      if ((tid & 63) == 0) { redq[tid >> 6] = sq; redk[tid >> 6] = sk; }
    }
    __syncthreads();
    if (tid < HEAD_D) {
      float qv = float(p.conv_out[kh * HEAD_D + tid]);
      float kv = float(p.conv_out[KEY_DIM + kh * HEAD_D + tid]);
      float nq = sqrtf(redq[0] + redq[1] + 1e-6f);
      float nk = sqrtf(redk[0] + redk[1] + 1e-6f);
      lq[tid] = qv * p.scale / nq;
      lk[tid] = kv / nk;
    }
    __syncthreads();

    const int row_local = tid >> 4;      // 0..31
    const int sub = tid & 15;            // 0..15
    const int k0 = sub * 8;
    const int row = vs * 32 + row_local; // 0..127
    float* srow = reinterpret_cast<float*>(ss) + ((size_t)h * HEAD_D + row) * HEAD_D + k0;
    // state 可能是 bf16：逐元素读
    TCS* srow_t = ss + ((size_t)h * HEAD_D + row) * HEAD_D + k0;
    float hs[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) hs[i] = float(srow_t[i]);

    const float gA = -__expf(p.A_log[h]);
    const float xa = float(p.ba[HV_LOCAL + h]) + p.dt_bias[h];
    const float decay = __expf(gA * softplus_f(xa));
    const float beta = 1.f / (1.f + __expf(-float(p.ba[h])));
    #pragma unroll
    for (int i = 0; i < 8; ++i) hs[i] *= decay;
    float kvdot = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) kvdot = fmaf(hs[i], lk[k0 + i], kvdot);
    #pragma unroll
    for (int off = 1; off <= 8; off <<= 1) kvdot += __shfl_xor(kvdot, off, 64);
    const float vval = float(p.conv_out[2 * KEY_DIM + h * HEAD_D + row]);
    const float dd = (vval - kvdot) * beta;
    float o = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      hs[i] = fmaf(dd, lk[k0 + i], hs[i]);
      o = fmaf(hs[i], lq[k0 + i], o);
    }
    #pragma unroll
    for (int off = 1; off <= 8; off <<= 1) o += __shfl_xor(o, off, 64);
    if (sub == 0) p.core_out[h * HEAD_D + row] = bf16(o);
    #pragma unroll
    for (int i = 0; i < 8; ++i) srow_t[i] = TCS(hs[i]);
    (void)srow;
  }

  epoch_barrier(p.sync_cnt, p.sync_rel, cta, NCTA, p.epoch_base + 3);

  // ---- S4 RMSNormGated（norm_before_gate=True: norm(x) * silu(z)），每 CTA 1 head（0..15）
  if (cta < HV_LOCAL) {
    const int h = cta;
    __shared__ float redn[2];
    if (tid < HEAD_D) {
      float xv = float(p.core_out[h * HEAD_D + tid]);
      float sq = xv * xv;
      #pragma unroll
      for (int off = 32; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 64);
      if ((tid & 63) == 0) redn[tid >> 6] = sq;
    }
    __syncthreads();
    if (tid < HEAD_D) {
      float xv = float(p.core_out[h * HEAD_D + tid]);
      float zv = float(p.qkvz[QKV_N + h * HEAD_D + tid]);  // z 从 4096 开始
      float rstd = rsqrtf((redn[0] + redn[1]) / HEAD_D + p.eps);
      float y = xv * rstd * float(p.norm_w[tid]) * silu_f(zv);
      p.norm_out[h * HEAD_D + tid] = bf16(y);
    }
  }

  epoch_barrier(p.sync_cnt, p.sync_rel, cta, NCTA, p.epoch_base + 4);

  // ---- S5 out_proj 局部部分和（RowParallel: K=2048 local, N=2048）
  gemv_bf16(p.norm_out, p.w_out, p.out_partial, HIDDEN, VAL_DIM, cta, NCTA, tid);
}

__global__ __launch_bounds__(NTHREADS, 1)
void gdn_seg1_kernel(Params p) {
  const int cta = blockIdx.x;
  const int tid = threadIdx.x;
  if (p.state_bf16) {
    bf16* cs = reinterpret_cast<bf16*>(p.conv_state) + (size_t)p.slot * p.conv_stride;
    bf16* ss = reinterpret_cast<bf16*>(p.ssm_state) + (size_t)p.slot * p.ssm_stride;
    gdn_body<bf16>(p, cta, tid, cs, ss);
  } else {
    float* cs = reinterpret_cast<float*>(p.conv_state) + (size_t)p.slot * p.conv_stride;
    float* ss = reinterpret_cast<float*>(p.ssm_state) + (size_t)p.slot * p.ssm_stride;
    gdn_body<float>(p, cta, tid, cs, ss);
  }
}

}  // namespace q4mono

extern "C" int q4gdn_seg1_launch(const void* p_struct, void* stream) {
  q4mono::Params p = *reinterpret_cast<const q4mono::Params*>(p_struct);
  q4mono::gdn_seg1_kernel<<<q4mono::NCTA, q4mono::NTHREADS, 0, (hipStream_t)stream>>>(p);
  return (int)hipGetLastError();
}
