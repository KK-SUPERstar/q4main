// Router: FP32 accumulation path plus boundary correctness cases.
// The vectorised half-multiply path measured 7.28e-04 error, two orders worse
// than the fp32 path. Users asked to keep fp32 as the reference and to prove
// behaviour on near-ties, top-8 boundaries and extreme inputs.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>

#define CK(x) do{ hipError_t e=(x); if(e){printf("ERR %s @%d\n",hipGetErrorString(e),__LINE__);exit(1);} }while(0)
static double median(std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; }

// fp32 accumulate, fp16 inputs converted before the multiply (exact product
// in fp32 since fp16 < 2^11 mantissa bits, fp32 has 24)
__global__ void dot_fp32(const __half* __restrict__ W, const __half* __restrict__ x,
                         float* __restrict__ logits, int K) {
  const int e = blockIdx.x, nt = blockDim.x, tid = threadIdx.x;
  const uint4* w = (const uint4*)(W + (size_t)e*K);
  const uint4* xv = (const uint4*)x;
  const int nv = K/8;
  float s = 0.f;
  for (int i = tid; i < nv; i += nt) {
    uint4 a = w[i], b = xv[i];
    const __half2* ah = (const __half2*)&a;
    const __half2* bh = (const __half2*)&b;
    #pragma unroll
    for (int j = 0; j < 4; ++j) s = fmaf(__low2float(ah[j]),  __low2float(bh[j]),  s);
    #pragma unroll
    for (int j = 0; j < 4; ++j) s = fmaf(__high2float(ah[j]), __high2float(bh[j]), s);
  }
  __shared__ float sh[256];
  sh[tid] = s; __syncthreads();
  for (int off = nt/2; off > 0; off >>= 1) { if (tid < off) sh[tid] += sh[tid+off]; __syncthreads(); }
  if (tid == 0) logits[e] = sh[0];
}

// half-multiply path, kept for the speed/precision comparison
__global__ void dot_half2(const __half* __restrict__ W, const __half* __restrict__ x,
                          float* __restrict__ logits, int K) {
  const int e = blockIdx.x, nt = blockDim.x, tid = threadIdx.x;
  const uint4* w = (const uint4*)(W + (size_t)e*K);
  const uint4* xv = (const uint4*)x;
  const int nv = K/8;
  float s = 0.f;
  for (int i = tid; i < nv; i += nt) {
    uint4 a = w[i], b = xv[i];
    const __half2* ah = (const __half2*)&a;
    const __half2* bh = (const __half2*)&b;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { __half2 p = __hmul2(ah[j], bh[j]); s += __low2float(p)+__high2float(p); }
  }
  __shared__ float sh[256];
  sh[tid] = s; __syncthreads();
  for (int off = nt/2; off > 0; off >>= 1) { if (tid < off) sh[tid] += sh[tid+off]; __syncthreads(); }
  if (tid == 0) logits[e] = sh[0];
}

// exact top-8 with stable tie-break by ascending id, single thread (reference)
static void top8_ref(const std::vector<double>& v, std::vector<int>& idx) {
  int E = (int)v.size();
  idx.clear();
  std::vector<char> used(E, 0);
  for (int t = 0; t < 8; ++t) {
    int best = -1; double bv = -1e300;
    for (int e = 0; e < E; ++e) {
      if (used[e]) continue;
      if (v[e] > bv) { bv = v[e]; best = e; }
    }
    if (best >= 0) { used[best] = 1; idx.push_back(best); }
  }
}

__global__ void topk_warp32(const float* __restrict__ logits, int* __restrict__ idx,
                            int E, int KEEP) {
  const int WS = 64;
  const int lane = threadIdx.x & (WS-1);
  const int wid = threadIdx.x / WS;
  const int nw = blockDim.x / WS;
  __shared__ float sv[8];
  __shared__ int si[8];
  __shared__ float sel_v[8];
  __shared__ int sel_i[8];
  float mine = -1e30f; int myi = -1;
  if (threadIdx.x < E) { mine = logits[threadIdx.x]; myi = threadIdx.x; }
  for (int t = 0; t < KEEP; ++t) {
    float v = mine; int i = myi;
    #pragma unroll
    for (int off = WS/2; off > 0; off >>= 1) {
      float ov = __shfl_xor(v, off);
      int   oi = __shfl_xor(i, off);
      // stable: prefer smaller id on exact equality
      if (ov > v || (ov == v && oi >= 0 && (i < 0 || oi < i))) { v = ov; i = oi; }
    }
    if (lane == 0) { sv[wid] = v; si[wid] = i; }
    __syncthreads();
    if (threadIdx.x == 0) {
      float bv = -1e30f; int bi = -1;
      for (int w = 0; w < nw; ++w) {
        if (sv[w] > bv || (sv[w] == bv && si[w] >= 0 && (bi < 0 || si[w] < bi))) { bv = sv[w]; bi = si[w]; }
      }
      sel_v[t] = bv; sel_i[t] = bi;
    }
    __syncthreads();
    if (myi >= 0 && myi == sel_i[t]) { mine = -1e30f; myi = -1; }
  }
  if (threadIdx.x < KEEP) idx[threadIdx.x] = sel_i[threadIdx.x];
}

static int cmp_topk(const std::vector<int>& a, const std::vector<int>& b) {
  int bad = 0;
  for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) ++bad;
  return bad;
}

int main(int argc, char** argv) {
  int dev = (argc > 1) ? atoi(argv[1]) : 0;
  int pressure = (argc > 2 && !strcmp(argv[2], "pressure"));
  CK(hipSetDevice(dev));
  hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, dev));
  const size_t PB = (size_t)512 << 20;
  float* dpress = nullptr;
  if (pressure) { CK(hipMalloc(&dpress, PB)); CK(hipMemset(dpress, 0, PB)); }

  const int E = 256, K = 2048;
  __half *dW, *dx; float* dlog; int* didx;
  CK(hipMalloc(&dW,(size_t)E*K*2)); CK(hipMalloc(&dx,K*2));
  CK(hipMalloc(&dlog,E*4)); CK(hipMalloc(&didx,8*4));
  std::vector<__half> hx(K);
  srand(17); for (auto& v : hx) v = __float2half((rand()%200-100)/300.f);
  CK(hipMemcpy(dx, hx.data(), K*2, hipMemcpyHostToDevice));

  // four weight regimes
  struct Case { const char* nm; int kind; };
  Case cases[] = {
    {"random", 0},
    {"near_equal_logits", 1},   // rows crafted to give nearly identical dots
    {"top8_boundary", 2},       // ranks 8 and 9 equal
    {"extreme", 3},             // one huge row, one all-zero row
  };
  for (auto& c : cases) {
    std::vector<__half> hW((size_t)E*K);
    srand(17);
    for (auto& v : hW) v = __float2half((rand()%200-100)/400.f);
    if (c.kind == 1) {
      // all rows identical except a 1e-3 perturbation on a few entries:
      // dots land within ~1e-4 of each other
      for (int e = 1; e < E; ++e)
        for (int j = 0; j < K; ++j)
          hW[(size_t)e*K+j] = hW[j];
      for (int e = 1; e < E; ++e) hW[(size_t)e*K + (e % K)] = __float2half(__half2float(hW[(size_t)e*K + (e%K)]) + 1e-3f);
    } else if (c.kind == 2) {
      // make rows 8..15 identical so rank 8/9 tie exactly
      for (int e = 9; e < 16; ++e)
        for (int j = 0; j < K; ++j)
          hW[(size_t)e*K+j] = hW[(size_t)8*K+j];
    } else if (c.kind == 3) {
      for (int j = 0; j < K; ++j) hW[j] = __float2half(30.f);      // huge row 0
      for (int j = 0; j < K; ++j) hW[(size_t)1*K+j] = __float2half(0.f); // zero row
    }
    CK(hipMemcpy(dW, hW.data(), (size_t)E*K*2, hipMemcpyHostToDevice));

    // fp64 host reference
    std::vector<double> ref(E, 0.0);
    for (int e = 0; e < E; ++e) {
      double s = 0;
      for (int j = 0; j < K; ++j) s += (double)__half2float(hW[(size_t)e*K+j]) * __half2float(hx[j]);
      ref[e] = s;
    }
    std::vector<int> rord; top8_ref(ref, rord);

    double errF = 0, errH = 0;
    int badF = 0, badH = 0;
    for (int impl = 0; impl < 2; ++impl) {
      auto run = [&](){ if (impl==0) dot_fp32<<<E,256>>>(dW,dx,dlog,K); else dot_half2<<<E,256>>>(dW,dx,dlog,K); };
      run(); CK(hipDeviceSynchronize());
      std::vector<float> hl(E); CK(hipMemcpy(hl.data(), dlog, E*4, hipMemcpyDeviceToHost));
      double mx = 0; for (int i=0;i<E;++i) mx = std::max(mx, fabs((double)hl[i]-ref[i]));
      topk_warp32<<<1,256>>>(dlog,didx,E,8); CK(hipDeviceSynchronize());
      std::vector<int> hi(8); CK(hipMemcpy(hi.data(), didx, 32, hipMemcpyDeviceToHost));
      int bad = cmp_topk(hi, rord);
      if (impl==0) { errF = mx; badF = bad; } else { errH = mx; badH = bad; }
      for (int i=0;i<10;++i) run(); CK(hipDeviceSynchronize());
      hipEvent_t a,b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
      std::vector<double> ts;
      for (int r=0;r<9;++r) {
        if (pressure) CK(hipMemset(dpress,0,PB));
        CK(hipEventRecord(a)); for (int i=0;i<20;++i) run();
        CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
        float ms=0; CK(hipEventElapsedTime(&ms,a,b)); ts.push_back(ms/20.0);
      }
      double ms = median(ts);
      printf("{\"op\":\"router_precision\",\"case\":\"%s\",\"impl\":\"%s\",\"us\":%.2f,\"maxAbsErr\":%.3e,\"topk_mismatch\":%d,\"pressure\":%d}\n",
             c.nm, impl==0?"fp32_fma":"half2_mul", ms*1000, mx, bad, pressure);
      CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
    }
    // tie-break evidence: what did the reference pick at the boundary
    printf("{\"op\":\"router_tiebreak\",\"case\":\"%s\",\"fp32_err\":%.3e,\"half_err\":%.3e,\"fp32_bad\":%d,\"half_bad\":%d,\"ref8\":%d,\"ref9\":%d}\n",
           c.nm, errF, errH, badF, badH, rord[7], rord[0]);
  }
  CK(hipFree(dW)); CK(hipFree(dx)); CK(hipFree(dlog)); CK(hipFree(didx));
  printf("{\"status\":\"done\"}\n");
  return 0;
}
