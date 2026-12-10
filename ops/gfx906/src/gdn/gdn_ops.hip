// Qwen4 GDN 算子微基准（gfx906 / FP16，SSM state 用 FP32 与生产 mamba_ssm_dtype 一致）
// 语义对齐生产实现：
//   conv1d  -> vllm/model_executor/layers/mamba/ops/causal_conv1d (depthwise, K=4)
//   decode  -> fused_recurrent_gated_delta_rule_packed_decode
// 真实规格：channels C=8192, conv_kernel K=4, num_k_heads=16, num_v_heads=32,
//           head_k_dim=head_v_dim=128, GQA 比 2:1
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>

#define CK(x) do { hipError_t _e=(x); if(_e!=hipSuccess){ \
  printf("{\"error\":\"%s\",\"msg\":\"%s\"}\n", #x, hipGetErrorString(_e)); exit(1);} } while(0)

static double median(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size()/2];
}

// ---------------- conv1d prefill ----------------
// v1: 每个 (token, channel-block) 一个 CTA, 权重每次重复读
__global__ void conv1d_prefill_v1(const __half* __restrict__ x, const __half* __restrict__ w,
                                  const __half* __restrict__ b, __half* __restrict__ y,
                                  int T, int C, int K) {
  const int t = blockIdx.y;
  const int c0 = blockIdx.x * blockDim.x + threadIdx.x;
  if (c0 >= C) return;
  float acc = __half2float(b[c0]);
  for (int k = 0; k < K; ++k) {
    int ts = t - (K - 1) + k;
    if (ts < 0) continue;
    acc += __half2float(w[(size_t)c0 * K + k]) * __half2float(x[(size_t)ts * C + c0]);
  }
  y[(size_t)t * C + c0] = __float2half(acc);
}

// v2: 每个 channel-block 一个 CTA, 权重常驻寄存器, 沿 T 顺序推进
__global__ void conv1d_prefill_v2(const __half* __restrict__ x, const __half* __restrict__ w,
                                  const __half* __restrict__ b, __half* __restrict__ y,
                                  int T, int C, int K) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  float w0 = __half2float(w[(size_t)c * K + 0]);
  float w1 = K > 1 ? __half2float(w[(size_t)c * K + 1]) : 0.f;
  float w2 = K > 2 ? __half2float(w[(size_t)c * K + 2]) : 0.f;
  float w3 = K > 3 ? __half2float(w[(size_t)c * K + 3]) : 0.f;
  const float bb = __half2float(b[c]);
  float h0 = 0.f, h1 = 0.f, h2 = 0.f;   // 历史 3 步
  for (int t = 0; t < T; ++t) {
    float cur = __half2float(x[(size_t)t * C + c]);
    float acc = bb + w0*h0 + w1*h1 + w2*h2 + w3*cur;
    y[(size_t)t * C + c] = __float2half(acc);
    h0 = h1; h1 = h2; h2 = cur;
  }
}

// v3: token 并行 + 每线程 8 通道向量化 (uint4 读写, w 走 L2)
__global__ void conv1d_prefill_v3(const __half* __restrict__ x, const __half* __restrict__ w,
                                  const __half* __restrict__ b, __half* __restrict__ y,
                                  int T, int C, int K) {
  const int c0 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  const int t = blockIdx.y;
  if (c0 + 8 > C) return;
  const uint4* wp = reinterpret_cast<const uint4*>(w + (size_t)c0 * K);
  uint4 wv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) wv[i] = wp[i];
  const __half* wh = reinterpret_cast<const __half*>(wv);
  uint4 bv = *reinterpret_cast<const uint4*>(b + c0);
  const __half* bh = reinterpret_cast<const __half*>(&bv);
  uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)t * C + c0);
  const __half* xh = reinterpret_cast<const __half*>(&xv);
  __align__(16) __half out[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    float acc = __half2float(bh[c]);
    for (int k = 0; k < K; ++k) {
      const int ts = t - (K - 1) + k;
      if (ts < 0) continue;
      acc += __half2float(wh[c*K + k]) * __half2float(x[(size_t)ts * C + c0 + c]);
    }
    out[c] = __float2half(acc);
  }
  *reinterpret_cast<uint4*>(y + (size_t)t * C + c0) = *reinterpret_cast<const uint4*>(out);
}

// ---------------- GDN decode (delta rule) ----------------
// S[h][i][j], h in [0,Hv), i (k-dim) in [0,D), j (v-dim) in [0,D); fp32
// S *= exp(g); kv[j] = sum_i S[i][j]*k[i]; d[j] = (v[j]-kv[j])*beta;
// S[i][j] += k[i]*d[j]; o[j] = sum_i S[i][j]*q[i]
// v1: 每 (head, j-block) 一个 CTA
__global__ void gdn_decode_v1(const float* __restrict__ S, const float* __restrict__ q,
                              const float* __restrict__ k, const float* __restrict__ v,
                              const float* __restrict__ beta, const float* __restrict__ g,
                              float* __restrict__ o,
                              int Hv, int Hk, int D) {
  const int h = blockIdx.x;
  const int jb = blockIdx.y;            // j block index
  const int JB = 32;                    // 每个 j block 处理 32 列
  const int j0 = jb * JB;
  if (j0 >= D) return;
  const int hk = (Hk == Hv) ? h : (h * Hk / Hv);
  const float* Sh = S + (size_t)h * D * D;
  const float* kh = k + (size_t)hk * D;
  const float* qh = q + (size_t)hk * D;
  const float decay = expf(g[h]);
  const float bt = beta[h];
  const int jn = (D - j0 < JB) ? (D - j0) : JB;
  float kv[JB];
  for (int j = 0; j < jn; ++j) kv[j] = 0.f;
  // pass1: decay + kv
  for (int i = 0; i < D; ++i) {
    const float ki = kh[i];
    float* row = const_cast<float*>(Sh) + (size_t)i * D + j0;
    for (int j = 0; j < jn; ++j) {
      float s = row[j] * decay;
      row[j] = s;
      kv[j] += s * ki;
    }
  }
  float d[JB];
  for (int j = 0; j < jn; ++j) d[j] = (v[(size_t)h * D + j0 + j] - kv[j]) * bt;
  // pass2: update + output
  float out[JB];
  for (int j = 0; j < jn; ++j) out[j] = 0.f;
  for (int i = 0; i < D; ++i) {
    const float ki = kh[i], qi = qh[i];
    float* row = const_cast<float*>(Sh) + (size_t)i * D + j0;
    for (int j = 0; j < jn; ++j) {
      float s = row[j] + ki * d[j];
      row[j] = s;
      out[j] += s * qi;
    }
  }
  for (int j = 0; j < jn; ++j) o[(size_t)h * D + j0 + j] = out[j];
}


// v3: same math as v2 but the column blocks are split across CTAs, so grid is
// Hv*SPLIT instead of Hv. Columns are independent, so no cross-CTA reduction.
template<int SPLIT>
__global__ void gdn_decode_v3(const float* __restrict__ S, const float* __restrict__ q,
                              const float* __restrict__ k, const float* __restrict__ v,
                              const float* __restrict__ beta, const float* __restrict__ g,
                              float* __restrict__ o, int Hv, int Hk, int D) {
  const int h  = blockIdx.x / SPLIT;
  const int jp = blockIdx.x % SPLIT;
  const int hk = (Hk == Hv) ? h : (h * Hk / Hv);
  extern __shared__ float ls3[];
  float* lk = ls3; float* lq = ls3 + D; float* ld = ls3 + 2*D; (void)ld;
  __shared__ float lkv3[8][32];
  __shared__ float lout3[8][32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int NW = blockDim.x >> 5;
  if (NW > 8) { if (tid == 0) lout3[0][0] = -1.f; return; }   // explicit capacity guard
  for (int i = tid; i < D; i += blockDim.x) { lk[i] = k[(size_t)hk*D+i]; lq[i] = q[(size_t)hk*D+i]; }
  __syncthreads();
  const float decay = expf(g[h]);
  const float bt = beta[h];
  float* Sh = const_cast<float*>(S) + (size_t)h * D * D;
  for (int jb = jp; jb < D/32; jb += SPLIT) {
    const int j = jb*32 + lane;
    float kv = 0.f;
    for (int i = warp; i < D; i += NW) {
      float s = Sh[(size_t)i*D + j] * decay;
      Sh[(size_t)i*D + j] = s;
      kv += s * lk[i];
    }
    lkv3[warp][lane] = kv;
    __syncthreads();
    float tot = 0.f;
    for (int w = 0; w < NW; ++w) tot += lkv3[w][lane];
    __syncthreads();
    const float dd = (v[(size_t)h*D + j] - tot) * bt;
    float out = 0.f;
    for (int i = warp; i < D; i += NW) {
      float s = Sh[(size_t)i*D + j] + lk[i] * dd;
      Sh[(size_t)i*D + j] = s;
      out += s * lq[i];
    }
    lout3[warp][lane] = out;
    __syncthreads();
    float otot = 0.f;
    for (int w = 0; w < NW; ++w) otot += lout3[w][lane];
    __syncthreads();
    o[(size_t)h*D + j] = otot;
  }
}

// v2: 每 head 一个 CTA, warp 覆盖 32 列, 行按 warp 切分, 合并访存
__global__ void gdn_decode_v2(const float* __restrict__ S, const float* __restrict__ q,
                              const float* __restrict__ k, const float* __restrict__ v,
                              const float* __restrict__ beta, const float* __restrict__ g,
                              float* __restrict__ o, int Hv, int Hk, int D) {
  const int h = blockIdx.x;
  const int hk = (Hk == Hv) ? h : (h * Hk / Hv);
  extern __shared__ float ls[];
  float* lk = ls;               // D
  float* lq = ls + D;           // D
  float* ld = ls + 2*D;         // D
  __shared__ float lkv[8][32];  // warp x lane 部分和 (NW<=8)
  __shared__ float lout[8][32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int NW = blockDim.x >> 5;
  for (int i = tid; i < D; i += blockDim.x) { lk[i] = k[(size_t)hk*D+i]; lq[i] = q[(size_t)hk*D+i]; }
  __syncthreads();
  const float decay = expf(g[h]);
  const float bt = beta[h];
  float* Sh = const_cast<float*>(S) + (size_t)h * D * D;
  // 每个 warp 负责 32 列 (lane 一列), 行按 warp 分片
  for (int jb = 0; jb < D/32; ++jb) {
    const int j = jb*32 + lane;
    float kv = 0.f;
    for (int i = warp; i < D; i += NW) {
      float s = Sh[(size_t)i*D + j] * decay;
      Sh[(size_t)i*D + j] = s;
      kv += s * lk[i];
    }
    lkv[warp][lane] = kv;
    __syncthreads();
    float tot = 0.f;
    for (int w = 0; w < NW; ++w) tot += lkv[w][lane];
    __syncthreads();
    const float dd = (v[(size_t)h*D + j] - tot) * bt;
    float out = 0.f;
    for (int i = warp; i < D; i += NW) {
      float s = Sh[(size_t)i*D + j] + lk[i] * dd;
      Sh[(size_t)i*D + j] = s;
      out += s * lq[i];
    }
    lout[warp][lane] = out;
    __syncthreads();
    float otot = 0.f;
    for (int w = 0; w < NW; ++w) otot += lout[w][lane];
    o[(size_t)h*D + j] = otot;
    __syncthreads();
  }
}

static void conv1d_ref(const std::vector<__half>& x, const std::vector<__half>& w,
                       const std::vector<__half>& b, std::vector<float>& y, int T, int C, int K) {
  for (int t = 0; t < T; ++t)
    for (int c = 0; c < C; ++c) {
      double acc = __half2float(b[c]);
      for (int k = 0; k < K; ++k) {
        int ts = t - (K-1) + k;
        if (ts < 0) continue;
        acc += (double)__half2float(w[(size_t)c*K+k]) * __half2float(x[(size_t)ts*C+c]);
      }
      y[(size_t)t*C+c] = (float)acc;
    }
}

#ifndef Q4_LIB_MODE
int main(int argc, char** argv) {
  int dev = (argc > 1 && argv[1][0] != '-') ? atoi(argv[1]) : 0;
  int pressure = (argc > 2 && !strcmp(argv[2], "pressure"));
  CK(hipSetDevice(dev));
  hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, dev));

  const int C = 8192, K = 4;
  const int Ts[] = {1, 64, 256, 1024};
  // 压力缓冲: 模拟完整模型访存, 冲掉 L2
  const size_t PB = (size_t)512 << 20;
  float* dpress = nullptr;
  if (pressure) { CK(hipMalloc(&dpress, PB)); CK(hipMemset(dpress, 0, PB)); }

  for (int ti = 0; ti < 4; ++ti) {
    const int T = Ts[ti];
    std::vector<__half> hx((size_t)T*C), hw((size_t)C*K), hb(C);
    srand(7);
    for (auto& z : hx) z = __float2half((rand()%200-100)/100.0f);
    for (auto& z : hw) z = __float2half((rand()%200-100)/200.0f);
    for (auto& z : hb) z = __float2half((rand()%100-50)/500.0f);
    std::vector<float> ref((size_t)T*C);
    conv1d_ref(hx, hw, hb, ref, T, C, K);

    __half *dx, *dw, *db, *dy; float* dyf;
    CK(hipMalloc(&dx, hx.size()*sizeof(__half)));
    CK(hipMalloc(&dw, hw.size()*sizeof(__half)));
    CK(hipMalloc(&db, hb.size()*sizeof(__half)));
    CK(hipMalloc(&dy, (size_t)T*C*sizeof(__half)));
    CK(hipMalloc(&dyf, (size_t)T*C*sizeof(float)));
    CK(hipMemcpy(dx, hx.data(), hx.size()*sizeof(__half), hipMemcpyHostToDevice));
    CK(hipMemcpy(dw, hw.data(), hw.size()*sizeof(__half), hipMemcpyHostToDevice));
    CK(hipMemcpy(db, hb.data(), hb.size()*sizeof(__half), hipMemcpyHostToDevice));
    std::vector<__half> got((size_t)T*C);

    auto run = [&](int impl) {
      if (impl == 1) conv1d_prefill_v1<<<dim3((C+255)/256, T), 256>>>(dx, dw, db, dy, T, C, K);
      else if (impl == 2) conv1d_prefill_v2<<<dim3((C+255)/256), 256>>>(dx, dw, db, dy, T, C, K);
      else conv1d_prefill_v3<<<dim3(C/8/256, T), 256>>>(dx, dw, db, dy, T, C, K);
    };
    auto bench = [&](int impl) -> double {
      for (int i = 0; i < 10; ++i) run(impl);
      CK(hipDeviceSynchronize());
      hipEvent_t a,b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
      std::vector<double> ts;
      for (int r = 0; r < 9; ++r) {
        if (pressure) CK(hipMemset(dpress, 0, PB));
        CK(hipEventRecord(a));
        for (int i = 0; i < 20; ++i) run(impl);
        CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
        float ms=0; CK(hipEventElapsedTime(&ms,a,b)); ts.push_back(ms/20.0);
      }
      CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
      return median(ts);
    };
    auto check = [&](int impl) -> double {
      run(impl); CK(hipDeviceSynchronize());
      CK(hipMemcpy(got.data(), dy, got.size()*sizeof(__half), hipMemcpyDeviceToHost));
      double mx = 0;
      for (size_t i = 0; i < got.size(); ++i) mx = std::max(mx, fabs((double)__half2float(got[i]) - ref[i]));
      return mx;
    };
    double mx1 = check(1), mx2 = check(2), mx3 = check(3);
    double ms1 = bench(1), ms2 = bench(2), ms3 = bench(3);
    double gb = (double)T*C*2/1e9;
    printf("{\"op\":\"conv1d_prefill\",\"T\":%d,\"C\":%d,\"K\":%d,\"impl\":\"v1_per_token\",\"ms\":%.4f,\"gbps\":%.2f,\"maxAbsErr\":%.3e}\n", T,C,K,ms1,gb/(ms1*1e-3),mx1);
    printf("{\"op\":\"conv1d_prefill\",\"T\":%d,\"C\":%d,\"K\":%d,\"impl\":\"v2_weight_resident\",\"ms\":%.4f,\"gbps\":%.2f,\"maxAbsErr\":%.3e}\n", T,C,K,ms2,gb/(ms2*1e-3),mx2);
    printf("{\"op\":\"conv1d_prefill\",\"T\":%d,\"C\":%d,\"K\":%d,\"impl\":\"v3_vec8_token_parallel\",\"ms\":%.4f,\"gbps\":%.2f,\"maxAbsErr\":%.3e}\n", T,C,K,ms3,gb/(ms3*1e-3),mx3);
    CK(hipFree(dx)); CK(hipFree(dw)); CK(hipFree(db)); CK(hipFree(dy)); CK(hipFree(dyf));
  }

  // ---------------- GDN decode ----------------
  const int Hv = 32, Hk = 16, D = 128;
  std::vector<float> hS((size_t)Hv*D*D), hq((size_t)Hk*D), hk_((size_t)Hk*D),
                     hv((size_t)Hv*D), hbe(Hv), hg(Hv), hout((size_t)Hv*D), refo((size_t)Hv*D);
  srand(11);
  for (auto& z : hS) z = (rand()%200-100)/500.0f;
  for (auto& z : hq) z = (rand()%200-100)/500.0f;
  for (auto& z : hk_) z = (rand()%200-100)/500.0f;
  for (auto& z : hv) z = (rand()%200-100)/500.0f;
  for (auto& z : hbe) z = (rand()%100)/200.0f;
  for (auto& z : hg) z = -0.05f * (rand()%100)/100.0f;

  // host 参考
  {
    std::vector<double> S(hS.begin(), hS.end());
    for (int h = 0; h < Hv; ++h) {
      int hkh = h * Hk / Hv;
      double decay = exp((double)hg[h]);
      double* Sh = &S[(size_t)h*D*D];
      std::vector<double> kv(D,0.0), dd(D,0.0), out(D,0.0);
      for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) Sh[(size_t)i*D+j] *= decay;
      for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) kv[j] += Sh[(size_t)i*D+j] * hk_[(size_t)hkh*D+i];
      for (int j = 0; j < D; ++j) dd[j] = (hv[(size_t)h*D+j] - kv[j]) * hbe[h];
      for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) Sh[(size_t)i*D+j] += hk_[(size_t)hkh*D+i] * dd[j];
      for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) out[j] += Sh[(size_t)i*D+j] * hq[(size_t)hkh*D+i];
      for (int j = 0; j < D; ++j) refo[(size_t)h*D+j] = (float)out[j];
    }
  }

  float *dS, *dq, *dk, *dv, *dbe, *dg, *do_, *da_;
  CK(hipMalloc(&dS, hS.size()*4)); CK(hipMalloc(&dq, hq.size()*4)); CK(hipMalloc(&dk, hk_.size()*4));
  CK(hipMalloc(&dv, hv.size()*4)); CK(hipMalloc(&dbe, Hv*4)); CK(hipMalloc(&dg, Hv*4));
  CK(hipMalloc(&do_, hout.size()*4)); CK(hipMalloc(&da_, 64*4));
  CK(hipMemcpy(dq, hq.data(), hq.size()*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dk, hk_.data(), hk_.size()*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dv, hv.data(), hv.size()*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dbe, hbe.data(), Hv*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dg, hg.data(), Hv*4, hipMemcpyHostToDevice));

  for (int impl = 1; impl <= 4; ++impl) {
    CK(hipMemcpy(dS, hS.data(), hS.size()*4, hipMemcpyHostToDevice));
    auto run = [&]() {
      if (impl == 1) gdn_decode_v1<<<dim3(Hv, D/32), 32>>>(dS,dq,dk,dv,dbe,dg,do_,Hv,Hk,D);
      else if (impl == 2) gdn_decode_v2<<<Hv, 256, sizeof(float)*3*D>>>(dS,dq,dk,dv,dbe,dg,do_,Hv,Hk,D);
      else if (impl == 3) gdn_decode_v3<2><<<Hv*2, 128, sizeof(float)*3*D>>>(dS,dq,dk,dv,dbe,dg,do_,Hv,Hk,D);
      else gdn_decode_v3<4><<<Hv*4, 128, sizeof(float)*3*D>>>(dS,dq,dk,dv,dbe,dg,do_,Hv,Hk,D);
    };
    run(); CK(hipDeviceSynchronize());
    CK(hipMemcpy(hout.data(), do_, hout.size()*4, hipMemcpyDeviceToHost));
    double mx = 0; for (size_t i = 0; i < hout.size(); ++i) mx = std::max(mx, fabs((double)hout[i]-refo[i]));
    for (int i = 0; i < 10; ++i) run();
    CK(hipDeviceSynchronize());
    hipEvent_t a,b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    std::vector<double> ts;
    for (int r = 0; r < 9; ++r) {
      if (pressure) CK(hipMemset(dpress, 0, PB));
      CK(hipEventRecord(a));
      for (int i = 0; i < 20; ++i) run();
      CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
      float ms=0; CK(hipEventElapsedTime(&ms,a,b)); ts.push_back(ms/20.0);
    }
    double ms = median(ts);
    // 读 S 一次 + 写 S 一次 + 读写 q/k/v/o
    double bytes = (double)Hv*D*D*4*2 + (double)(Hk*D*2 + Hv*D*2)*4;
    printf("{\"op\":\"gdn_decode\",\"Hv\":%d,\"Hk\":%d,\"D\":%d,\"impl\":\"%s\",\"ms\":%.4f,\"gbps\":%.2f,\"maxAbsErr\":%.3e,\"pressure\":%d}\n",
           Hv,Hk,D, impl==1?"v1_colblock":impl==2?"v2_warp_coalesced":impl==3?"v3_2cta_128":"v3_4cta_128", ms, bytes/1e9/(ms*1e-3), mx, pressure);
    CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
  }

  hipFuncAttributes at{};
  CK(hipFuncGetAttributes(&at, (const void*)gdn_decode_v2));
  printf("{\"res\":\"gdn_decode_v2\",\"regs\":%d,\"lds\":%d}\n", at.numRegs, (int)at.sharedSizeBytes);
  printf("{\"status\":\"done\",\"arch\":\"%s\",\"cu\":%d}\n", prop.gcnArchName, prop.multiProcessorCount);
  return 0;
}

#endif  // Q4_LIB_MODE
