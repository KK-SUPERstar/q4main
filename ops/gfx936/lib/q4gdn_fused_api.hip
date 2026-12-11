// GDN 生产算子：A 级（逐元素融合）与 B 级（状态更新与输出融合）
//
// 语义与 gdn_ops.hip::gdn_decode_v3 完全一致（gated delta rule）：
//   S <- decay*S ; kv = k^T S ; dd = (v - kv)*beta ; S <- S + k⊗dd ; y = S^T q
// 其中 decay = exp(g[h])，beta = beta[h]，S 为 fp32 [Hv][D][D]，D=128。
//
// A 级改动：把输出门 SiLU 与 per-head 标量（decay/beta）在 CTA 内只算一次，
//          消掉单独的输出门 kernel（每层 −1 次发射），不改变任何数值路径。
// B 级改动：把 decay*S 与更新后的状态放进寄存器，状态矩阵**只写一次**而不是两次；
//          k 也从寄存器复用。写入流量减半，状态矩阵不再被读两次。
//
// 两版都必须逐元素保持原运算顺序（乘/加顺序不变），否则 fp32 结果会漂移；
// 等价性由 acceptance/math/gdn_state_error.py 在 CPU 上按同一顺序复算校验。
#pragma once
#define Q4_LIB_MODE 1
#include "gdn_ops.hip"   // 由 -I<legacy>/gdn 提供

namespace q4gdn {

__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }

// A：v3 语义 + 输出门融合 + 标量提升。SPLIT=4 时每 head 四个 CTA，列按 32 切分。
template <int SPLIT>
__global__ void gdn_decode_a(const float* __restrict__ S, const float* __restrict__ q,
                             const float* __restrict__ k, const float* __restrict__ v,
                             const float* __restrict__ beta, const float* __restrict__ g,
                             const float* __restrict__ gate, float* __restrict__ o,
                             int Hv, int Hk, int D) {
  const int h  = blockIdx.x / SPLIT;
  const int jp = blockIdx.x % SPLIT;
  const int hk = (Hk == Hv) ? h : (h * Hk / Hv);
  extern __shared__ float ls3[];
  float* lk = ls3; float* lq = ls3 + D;
  __shared__ float red[8][32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int NW = blockDim.x >> 5;
  if (NW > 8) { if (tid == 0) red[0][0] = -1.f; return; }
  if (tid == 0) { ls3[2 * D] = expf(g[h]); ls3[2 * D + 1] = beta[h]; }
  for (int i = tid; i < D; i += blockDim.x) { lk[i] = k[(size_t)hk * D + i]; lq[i] = q[(size_t)hk * D + i]; }
  __syncthreads();
  const float decay = ls3[2 * D];
  const float bt = ls3[2 * D + 1];
  float* Sh = const_cast<float*>(S) + (size_t)h * D * D;
  for (int jb = jp; jb < D / 32; jb += SPLIT) {
    const int j = jb * 32 + lane;
    float kv = 0.f;
    for (int i = warp; i < D; i += NW) {
      float s = Sh[(size_t)i * D + j] * decay;
      Sh[(size_t)i * D + j] = s;
      kv += s * lk[i];
    }
    red[warp][lane] = kv;
    __syncthreads();
    float tot = 0.f;
    for (int w = 0; w < NW; ++w) tot += red[w][lane];
    __syncthreads();
    const float dd = (v[(size_t)h * D + j] - tot) * bt;
    float out = 0.f;
    for (int i = warp; i < D; i += NW) {
      float s = Sh[(size_t)i * D + j] + lk[i] * dd;
      Sh[(size_t)i * D + j] = s;
      out += s * lq[i];
    }
    red[warp][lane] = out;
    __syncthreads();
    float otot = 0.f;
    for (int w = 0; w < NW; ++w) otot += red[w][lane];
    // A 级唯一新增：输出门 SiLU 就地融合，省掉独立 kernel
    o[(size_t)h * D + j] = gate ? otot * silu(gate[(size_t)h * D + j]) : otot;
    __syncthreads();
  }
}

// B：单 CTA 覆盖 128 列（4 warp × 32 lane），状态与 k 常驻寄存器，状态只写一次。
// ROWS = D / NW，要求 D % NW == 0 且 ROWS 编译期已知（D=128, NW=4 -> 32）。
template <int NW, int ROWS>
__global__ void gdn_decode_b(const float* __restrict__ S, const float* __restrict__ q,
                             const float* __restrict__ k, const float* __restrict__ v,
                             const float* __restrict__ beta, const float* __restrict__ g,
                             float* __restrict__ o, int Hv, int Hk, int D) {
  const int h = blockIdx.x;
  const int hk = (Hk == Hv) ? h : (h * Hk / Hv);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  extern __shared__ float ls2[];
  float* lq = ls2; float* lk = ls2 + D;
  __shared__ float red[8][32];
  if (tid == 0) { ls2[2 * D] = expf(g[h]); ls2[2 * D + 1] = beta[h]; }
  for (int i = tid; i < D; i += blockDim.x) { lk[i] = k[(size_t)hk * D + i]; lq[i] = q[(size_t)hk * D + i]; }
  __syncthreads();
  const float decay = ls2[2 * D];
  const float bt = ls2[2 * D + 1];
  float* Sh = const_cast<float*>(S) + (size_t)h * D * D;
  // NW==4 时 4 个 warp 覆盖 32 列，列按 jb 轮转，每 CTA 处理 D 列
  for (int jb = 0; jb < D / 32; ++jb) {
    const int col = jb * 32 + lane;
    float s[ROWS];
    float kr[ROWS];
    float kv = 0.f;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const int i = warp + r * NW;
      kr[r] = lk[i];
      s[r] = Sh[(size_t)i * D + col] * decay;
      kv += s[r] * kr[r];
    }
    red[warp][lane] = kv;
    __syncthreads();
    float tot = 0.f;
    for (int w = 0; w < NW; ++w) tot += red[w][lane];
    __syncthreads();
    const float dd = (v[(size_t)h * D + col] - tot) * bt;
    float out = 0.f;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const int i = warp + r * NW;
      s[r] += kr[r] * dd;
      out += s[r] * lq[i];
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const int i = warp + r * NW;
      Sh[(size_t)i * D + col] = s[r];      // 只写一次
    }
    red[warp][lane] = out;
    __syncthreads();
    float otot = 0.f;
    for (int w = 0; w < NW; ++w) otot += red[w][lane];
    o[(size_t)h * D + col] = otot;
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// C 级：单层多阶段常驻内核（persistent v1）
// 一次 launch 处理同一 GDN 层的 T 个 decode 步。每 head 一个 CTA 常驻，
// 步间 __syncthreads() 完成依赖，无全局 barrier、无再发射。
// 每步语义与 gdn_decode_v3 完全一致（先 decay 再 kv 再 delta 更新），
// 输出门 SiLU 就地融合（与 A 级相同）。
// 数学：第 t 步 S_t 只依赖 S_{t-1} 与本步 (q,k,v,beta,g)，故 T 步串行循环合法；
// 步间顺序与“T 次独立 launch”逐位一致（同一运算顺序，无重排）。
// ---------------------------------------------------------------------------
template <int SPLIT>
__global__ void gdn_decode_c(const float* __restrict__ S, const float* __restrict__ q,
                             const float* __restrict__ k, const float* __restrict__ v,
                             const float* __restrict__ beta, const float* __restrict__ g,
                             const float* __restrict__ gate, float* __restrict__ o,
                             int Hv, int Hk, int D, int T,
                             size_t ldq, size_t ldk, size_t ldv, size_t ldb, size_t ldg,
                             size_t ldgate, size_t ldo) {
  const int h  = blockIdx.x / SPLIT;
  const int jp = blockIdx.x % SPLIT;
  const int hk = (Hk == Hv) ? h : (h * Hk / Hv);
  extern __shared__ float ls3[];
  float* lk = ls3; float* lq = ls3 + D;
  __shared__ float red[8][32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int NW = blockDim.x >> 5;
  if (NW > 8) { if (tid == 0) red[0][0] = -1.f; return; }
  float* Sh = const_cast<float*>(S) + (size_t)h * D * D;
  for (int t = 0; t < T; ++t) {
    // 标量 per-step（beta/g 是每步可变的；decay 由 g 重算，与 v3 一致）
    if (tid == 0) { ls3[2 * D] = expf(g[(size_t)t * ldg + h]); ls3[2 * D + 1] = beta[(size_t)t * ldb + h]; }
    for (int i = tid; i < D; i += blockDim.x) {
      lk[i] = k[(size_t)t * ldk + (size_t)hk * D + i];
      lq[i] = q[(size_t)t * ldq + (size_t)hk * D + i];
    }
    __syncthreads();
    const float decay = ls3[2 * D];
    const float bt = ls3[2 * D + 1];
    for (int jb = jp; jb < D / 32; jb += SPLIT) {
      const int j = jb * 32 + lane;
      float kv = 0.f;
      for (int i = warp; i < D; i += NW) {
        float s = Sh[(size_t)i * D + j] * decay;
        Sh[(size_t)i * D + j] = s;
        kv += s * lk[i];
      }
      red[warp][lane] = kv;
      __syncthreads();
      float tot = 0.f;
      for (int w = 0; w < NW; ++w) tot += red[w][lane];
      __syncthreads();
      const float dd = (v[(size_t)t * ldv + (size_t)h * D + j] - tot) * bt;
      float out = 0.f;
      for (int i = warp; i < D; i += NW) {
        float s = Sh[(size_t)i * D + j] + lk[i] * dd;
        Sh[(size_t)i * D + j] = s;
        out += s * lq[i];
      }
      red[warp][lane] = out;
      __syncthreads();
      float otot = 0.f;
      for (int w = 0; w < NW; ++w) otot += red[w][lane];
      o[(size_t)t * ldo + (size_t)h * D + j] =
          gate ? otot * q4gdn::silu(gate[(size_t)t * ldgate + (size_t)h * D + j]) : otot;
      __syncthreads();
    }
    __syncthreads();   // 步边界：S 全部写回后，下一 t 才可见
  }
}

}  // namespace q4gdn

extern "C" {

// A 级入口。block 仍取 128（SPLIT=4）。gate 可为 nullptr（等价于旧行为）。
int q4_gdn_decode_a(const void* S, const void* q, const void* k, const void* v,
                    const void* beta, const void* g, const void* gate, void* o,
                    int Hv, int Hk, int D, hipStream_t st) {
  if (D != 128) return -3;
  q4gdn::gdn_decode_a<4><<<Hv * 4, 128, sizeof(float) * (2 * D + 2), st>>>(
      (const float*)S, (const float*)q, (const float*)k, (const float*)v,
      (const float*)beta, (const float*)g, (const float*)gate, (float*)o, Hv, Hk, D);
  return (int)hipGetLastError();
}

// B 级入口。单 CTA/head，128 线程，寄存器驻留 D/NW=32 行。
// 实测 VGPR 238/256（93%），接近上限；B16 是低寄存器对照（VGPR 预期 ~120）。
int q4_gdn_decode_b(const void* S, const void* q, const void* k, const void* v,
                    const void* beta, const void* g, void* o,
                    int Hv, int Hk, int D, hipStream_t st) {
  if (D != 128) return -3;
  q4gdn::gdn_decode_b<4, 32><<<Hv, 128, sizeof(float) * (2 * D + 2), st>>>(
      (const float*)S, (const float*)q, (const float*)k, (const float*)v,
      (const float*)beta, (const float*)g, (float*)o, Hv, Hk, D);
  return (int)hipGetLastError();
}

// C 级入口：SPLIT=4，一次 launch 跑 T 步。gate 可为 nullptr（退回纯 v3 语义）。
int q4_gdn_decode_c(const void* S, const void* q, const void* k, const void* v,
                    const void* beta, const void* g, const void* gate, void* o,
                    int Hv, int Hk, int D, int T,
                    size_t ldq, size_t ldk, size_t ldv, size_t ldb, size_t ldg,
                    size_t ldgate, size_t ldo, hipStream_t st) {
  if (D != 128 || T < 1) return -3;
  q4gdn::gdn_decode_c<4><<<Hv * 4, 128, sizeof(float) * (2 * D + 2), st>>>(
      (const float*)S, (const float*)q, (const float*)k, (const float*)v,
      (const float*)beta, (const float*)g, (const float*)gate, (float*)o,
      Hv, Hk, D, T, ldq, ldk, ldv, ldb, ldg, ldgate, ldo);
  return (int)hipGetLastError();
}

// B16：NW=8 warps × ROWS=16，寄存器驻留减半，256 线程/CTA。
int q4_gdn_decode_b16(const void* S, const void* q, const void* k, const void* v,
                      const void* beta, const void* g, void* o,
                      int Hv, int Hk, int D, hipStream_t st) {
  if (D != 128) return -3;
  q4gdn::gdn_decode_b<8, 16><<<Hv, 256, sizeof(float) * (2 * D + 2), st>>>(
      (const float*)S, (const float*)q, (const float*)k, (const float*)v,
      (const float*)beta, (const float*)g, (float*)o, Hv, Hk, D);
  return (int)hipGetLastError();
}

}  // extern "C"
