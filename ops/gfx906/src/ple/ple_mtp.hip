// PLE (n-gram lookup / gate+conv+writeback) and MTP (fc_embedding, rollback)
// Real specs from ops/common/qwen4_shapes.txt:
//   ngram shard_0..127  [1250028, 128] half   -> 305.18 MiB each, 38.15 GiB total
//   ple.key_proj [8192,2048]  ple.value_proj [2048,2048]  ple.conv1d [8192,1,4]
//   mtp.fc_embedding [2048,2048]  mtp.fc_hidden [2048,2048]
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

// ---------------- n-gram gather ----------------
// v1: one thread per output row, thread reads 128 half itself
__global__ void gather_v1(const __half* tab, const int* ids, __half* out, int N, int D) {
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i >= N) return;
  const __half* src = tab + (size_t)ids[i]*D;
  __half* dst = out + (size_t)i*D;
  for (int d = 0; d < D; ++d) dst[d] = src[d];
}
// v2: one wavefront per row, WS lanes each take D/WS contiguous halves
__global__ void gather_v2(const __half* tab, const int* ids, __half* out, int N, int D) {
  const int WS = warpSize;
  const int i = (int)((blockIdx.x*blockDim.x + threadIdx.x)/WS);
  if (i >= N) return;
  const int lane = threadIdx.x & (WS-1);
  const int PER = D/WS;
  const __half* src = tab + (size_t)ids[i]*D + lane*PER;
  __half* dst = out + (size_t)i*D + lane*PER;
  if (PER == 2) { *(__half2*)dst = *(__half2*)src; }
  else for (int d = 0; d < PER; ++d) dst[d] = src[d];
}

// ---------------- ple gate * conv + residual ----------------
// y[t][c] = sigmoid(g[t][c]) * (b[c] + sum_k w[c][k]*z[t-3+k][c]) + r[t][c]
__global__ void ple_fused(const __half* z, const __half* g, const __half* r,
                          const __half* w, const __half* b, __half* y,
                          int T, int C) {
  int idx = blockIdx.x*blockDim.x + threadIdx.x;      // (t, c)
  int c = idx % C, t = idx / C;
  if (t >= T) return;
  float acc = __half2float(b[c]);
  for (int k = 0; k < 4; ++k) {
    int ts = t - 3 + k; if (ts < 0) ts = 0;
    acc += __half2float(w[(size_t)c*4 + k]) * __half2float(z[(size_t)ts*C + c]);
  }
  float gg = 1.f/(1.f + __expf(-__half2float(g[(size_t)t*C + c])));
  y[(size_t)t*C + c] = __float2half(gg*acc + __half2float(r[(size_t)t*C + c]));
}
__global__ void conv_only(const __half* z, const __half* w, const __half* b, __half* y, int T, int C) {
  int idx = blockIdx.x*blockDim.x + threadIdx.x;
  int c = idx % C, t = idx / C;
  if (t >= T) return;
  float acc = __half2float(b[c]);
  for (int k = 0; k < 4; ++k) { int ts = t-3+k; if (ts<0) ts=0; acc += __half2float(w[(size_t)c*4+k])*__half2float(z[(size_t)ts*C+c]); }
  y[(size_t)t*C + c] = __float2half(acc);
}
__global__ void gate_only(const __half* y, const __half* g, const __half* r, __half* o, int T, int C) {
  int idx = blockIdx.x*blockDim.x + threadIdx.x;
  if (idx >= T*C) return;
  float gg = 1.f/(1.f + __expf(-__half2float(g[idx])));
  o[idx] = __float2half(gg*__half2float(y[idx]) + __half2float(r[idx]));
}

// ---------------- mtp fc_embedding: two [2048,2048] GEMV sharing one x ----------------
// out0[n] = sum_k W0[n][k] x[k];  out1[n] = sum_k W1[n][k] x[k]
__global__ void fc2_gemv(const __half* W0, const __half* W1, const __half* x,
                         __half* o0, __half* o1, int N, int K) {
  int n = blockIdx.x*blockDim.x + threadIdx.x;
  if (n >= N) return;
  const __half* w0 = W0 + (size_t)n*K;
  const __half* w1 = W1 + (size_t)n*K;
  float a0 = 0.f, a1 = 0.f;
  for (int k = 0; k < K; ++k) { float xv = __half2float(x[k]); a0 += __half2float(w0[k])*xv; a1 += __half2float(w1[k])*xv; }
  o0[n] = __float2half(a0); o1[n] = __float2half(a1);
}
__global__ void fc1_gemv(const __half* W, const __half* x, __half* o, int N, int K) {
  int n = blockIdx.x*blockDim.x + threadIdx.x;
  if (n >= N) return;
  const __half* w = W + (size_t)n*K;
  float a = 0.f;
  for (int k = 0; k < K; ++k) a += __half2float(w[k])*__half2float(x[k]);
  o[n] = __float2half(a);
}

int main(int argc, char** argv) {
  int dev = (argc > 1) ? atoi(argv[1]) : 0;
  int pressure = (argc > 2 && !strcmp(argv[2], "pressure"));
  const char* only = (argc > 3) ? argv[3] : "";
  CK(hipSetDevice(dev));
  hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, dev));
  const size_t PB = (size_t)512 << 20;
  float* dpress = nullptr;
  if (pressure) { CK(hipMalloc(&dpress, PB)); CK(hipMemset(dpress, 0, PB)); }
  int do_gather = !only[0] || !strcmp(only,"gather");
  int do_ple = !only[0] || !strcmp(only,"ple");
  int do_mtp = !only[0] || !strcmp(only,"mtp");

  // ---------------- n-gram gather ----------------
  if (do_gather) {
    const int D = 128, V = 1250028;
    // one real-size shard (305 MiB) is fine on a 16 GB card
    __half* dtab; CK(hipMalloc(&dtab, (size_t)V*D*2));
    CK(hipMemset(dtab, 0, (size_t)V*D*2));
    const int Ns[] = {1, 8, 64, 512};
    for (int ni = 0; ni < 4; ++ni) {
      int N = Ns[ni];
      std::vector<int> ids(N); srand(7); for (auto& v : ids) v = rand()%V;
      int *did; __half* dout;
      CK(hipMalloc(&did, N*4)); CK(hipMalloc(&dout, (size_t)N*D*2));
      CK(hipMemcpy(did, ids.data(), N*4, hipMemcpyHostToDevice));
      for (int impl = 1; impl <= 2; ++impl) {
        auto run = [&](){
          if (impl == 1) gather_v1<<<(N+63)/64, 64>>>(dtab, did, dout, N, D);
          else { int b = 256, wpc = prop.warpSize ? 256/prop.warpSize : 8; gather_v2<<<(N+wpc-1)/wpc, b>>>(dtab, did, dout, N, D); }
        };
        run(); CK(hipDeviceSynchronize());
        for (int i = 0; i < 10; ++i) run(); CK(hipDeviceSynchronize());
        hipEvent_t a,b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
        std::vector<double> ts;
        for (int r = 0; r < 9; ++r) {
          if (pressure) CK(hipMemset(dpress, 0, PB));
          CK(hipEventRecord(a)); for (int i = 0; i < 20; ++i) run();
          CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
          float ms=0; CK(hipEventElapsedTime(&ms,a,b)); ts.push_back(ms/20.0);
        }
        double ms = median(ts);
        double bytes = (double)N*D*2;
        printf("{\"op\":\"ngram_gather\",\"N\":%d,\"D\":%d,\"impl\":\"%s\",\"us\":%.2f,\"gbps\":%.2f,\"ns_per_row\":%.1f,\"pressure\":%d}\n",
               N, D, impl==1?"v1_thread_per_row":"v2_wave_per_row", ms*1000, bytes/1e9/(ms*1e-3), ms*1e6/N, pressure);
        CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
      }
      CK(hipFree(did)); CK(hipFree(dout));
    }
    CK(hipFree(dtab));
  }

  // ---------------- ple gate*conv + residual ----------------
  if (do_ple) {
    const int C = 8192;
    const int Ts[] = {1, 32, 256};
    for (int ti = 0; ti < 3; ++ti) {
      int T = Ts[ti];
      size_t n = (size_t)T*C;
      std::vector<__half> z(n), g(n), r(n), w((size_t)C*4), bb(C);
      srand(11); for (auto& v : z) v = __float2half((rand()%200-100)/400.f);
      for (auto& v : g) v = __float2half((rand()%200-100)/200.f);
      for (auto& v : r) v = __float2half((rand()%200-100)/400.f);
      for (auto& v : w) v = __float2half((rand()%100)/400.f);
      for (auto& v : bb) v = __float2half((rand()%100)/400.f);
      __half *dz,*dg,*dr,*dw,*db,*dy,*dy2;
      CK(hipMalloc(&dz,n*2)); CK(hipMalloc(&dg,n*2)); CK(hipMalloc(&dr,n*2));
      CK(hipMalloc(&dw,(size_t)C*4*2)); CK(hipMalloc(&db,C*2));
      CK(hipMalloc(&dy,n*2)); CK(hipMalloc(&dy2,n*2));
      CK(hipMemcpy(dz,z.data(),n*2,hipMemcpyHostToDevice));
      CK(hipMemcpy(dg,g.data(),n*2,hipMemcpyHostToDevice));
      CK(hipMemcpy(dr,r.data(),n*2,hipMemcpyHostToDevice));
      CK(hipMemcpy(dw,w.data(),(size_t)C*4*2,hipMemcpyHostToDevice));
      CK(hipMemcpy(db,bb.data(),C*2,hipMemcpyHostToDevice));
      int grid = (int)((n + 255)/256);
      // reference
      std::vector<__half> ref(n);
      for (int t = 0; t < T; ++t) for (int c = 0; c < C; ++c) {
        float acc = __half2float(bb[c]);
        for (int k = 0; k < 4; ++k) { int ts = t-3+k; if (ts<0) ts=0; acc += __half2float(w[(size_t)c*4+k])*__half2float(z[(size_t)ts*C+c]); }
        float gg = 1.f/(1.f+expf(-__half2float(g[(size_t)t*C+c])));
        ref[(size_t)t*C+c] = __float2half(gg*acc + __half2float(r[(size_t)t*C+c]));
      }
      for (int impl = 1; impl <= 2; ++impl) {
        auto run = [&](){
          if (impl == 1) ple_fused<<<grid,256>>>(dz,dg,dr,dw,db,dy,T,C);
          else { conv_only<<<grid,256>>>(dz,dw,db,dy2,T,C); gate_only<<<grid,256>>>(dy2,dg,dr,dy,T,C); }
        };
        run(); CK(hipDeviceSynchronize());
        std::vector<__half> got(n); CK(hipMemcpy(got.data(),dy,n*2,hipMemcpyDeviceToHost));
        double mx = 0; for (size_t i = 0; i < n; ++i) mx = std::max(mx, fabs((double)__half2float(got[i])-__half2float(ref[i])));
        for (int i = 0; i < 10; ++i) run(); CK(hipDeviceSynchronize());
        hipEvent_t a,b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
        std::vector<double> ts;
        for (int r2 = 0; r2 < 9; ++r2) {
          if (pressure) CK(hipMemset(dpress, 0, PB));
          CK(hipEventRecord(a)); for (int i = 0; i < 20; ++i) run();
          CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
          float ms=0; CK(hipEventElapsedTime(&ms,a,b)); ts.push_back(ms/20.0);
        }
        double ms = median(ts);
        double bytes = (double)n*2*4 + (double)n*2;
        printf("{\"op\":\"ple_gate_conv_wb\",\"T\":%d,\"C\":%d,\"impl\":\"%s\",\"us\":%.2f,\"gbps\":%.2f,\"maxAbsErr\":%.3e,\"pressure\":%d}\n",
               T, C, impl==1?"fused_1launch":"split_2launch", ms*1000, bytes/1e9/(ms*1e-3), mx, pressure);
        CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
      }
      CK(hipFree(dz)); CK(hipFree(dg)); CK(hipFree(dr));
      CK(hipFree(dw)); CK(hipFree(db)); CK(hipFree(dy)); CK(hipFree(dy2));
    }
  }

  // ---------------- mtp fc_embedding + rollback ----------------
  if (do_mtp) {
    const int N = 2048, K = 2048;
    std::vector<__half> W0((size_t)N*K), W1((size_t)N*K), x(K), o0(N), o1(N), r0(N), r1(N);
    srand(13); for (auto& v : W0) v = __float2half((rand()%200-100)/500.f);
    for (auto& v : W1) v = __float2half((rand()%200-100)/500.f);
    for (auto& v : x) v = __float2half((rand()%200-100)/300.f);
    __half *dW0,*dW1,*dx,*do0,*do1;
    CK(hipMalloc(&dW0,(size_t)N*K*2)); CK(hipMalloc(&dW1,(size_t)N*K*2)); CK(hipMalloc(&dx,K*2));
    CK(hipMalloc(&do0,N*2)); CK(hipMalloc(&do1,N*2));
    CK(hipMemcpy(dW0,W0.data(),(size_t)N*K*2,hipMemcpyHostToDevice));
    CK(hipMemcpy(dW1,W1.data(),(size_t)N*K*2,hipMemcpyHostToDevice));
    CK(hipMemcpy(dx,x.data(),K*2,hipMemcpyHostToDevice));
    for (int n = 0; n < N; ++n) { double a=0,b=0; for (int k=0;k<K;++k){ float xv=__half2float(x[k]); a+=(double)__half2float(W0[(size_t)n*K+k])*xv; b+=(double)__half2float(W1[(size_t)n*K+k])*xv; } r0[n]=__float2half((float)a); r1[n]=__float2half((float)b); }
    for (int impl = 1; impl <= 2; ++impl) {
      auto run = [&](){
        if (impl == 1) { fc1_gemv<<<(N+63)/64,64>>>(dW0,dx,do0,N,K); fc1_gemv<<<(N+63)/64,64>>>(dW1,dx,do1,N,K); }
        else fc2_gemv<<<(N+63)/64,64>>>(dW0,dW1,dx,do0,do1,N,K);
      };
      run(); CK(hipDeviceSynchronize());
      std::vector<__half> g0(N), g1(N);
      CK(hipMemcpy(g0.data(),do0,N*2,hipMemcpyDeviceToHost));
      CK(hipMemcpy(g1.data(),do1,N*2,hipMemcpyDeviceToHost));
      double mx = 0; for (int i=0;i<N;++i){ mx=std::max(mx,fabs((double)__half2float(g0[i])-__half2float(r0[i]))); mx=std::max(mx,fabs((double)__half2float(g1[i])-__half2float(r1[i]))); }
      for (int i = 0; i < 10; ++i) run(); CK(hipDeviceSynchronize());
      hipEvent_t a,b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
      std::vector<double> ts;
      for (int r = 0; r < 9; ++r) {
        if (pressure) CK(hipMemset(dpress, 0, PB));
        CK(hipEventRecord(a)); for (int i = 0; i < 20; ++i) run();
        CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
        float ms=0; CK(hipEventElapsedTime(&ms,a,b)); ts.push_back(ms/20.0);
      }
      double ms = median(ts);
      double bytes = 2.0*N*K*2 + K*2 + 2.0*N*2;
      printf("{\"op\":\"mtp_fc_embedding\",\"N\":%d,\"K\":%d,\"impl\":\"%s\",\"us\":%.2f,\"gbps\":%.2f,\"maxAbsErr\":%.3e,\"pressure\":%d}\n",
             N,K, impl==1?"two_launch":"fused_one_launch", ms*1000, bytes/1e9/(ms*1e-3), mx, pressure);
      CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
    }
    CK(hipFree(dW0)); CK(hipFree(dW1)); CK(hipFree(dx)); CK(hipFree(do0)); CK(hipFree(do1));

    // rollback: revert KV cache for L tokens, 2 kv heads x 256 dim, fp16
    const int KVH = 2, KD = 256, per = KVH*KD*2;
    const int Ls[] = {1, 32, 512};
    __half *src, *dst;
    CK(hipMalloc(&src, (size_t)512*per)); CK(hipMalloc(&dst, (size_t)512*per));
    CK(hipMemset(src, 0, (size_t)512*per)); CK(hipMemset(dst, 0, (size_t)512*per));
    for (int li = 0; li < 3; ++li) {
      int L = Ls[li]; size_t bytes = (size_t)L*per;
      auto run = [&](){ CK(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToDevice)); };
      run(); CK(hipDeviceSynchronize());
      for (int i=0;i<10;++i) run(); CK(hipDeviceSynchronize());
      hipEvent_t a,b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
      std::vector<double> ts;
      for (int r = 0; r < 9; ++r) {
        CK(hipEventRecord(a)); for (int i=0;i<20;++i) run();
        CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
        float ms=0; CK(hipEventElapsedTime(&ms,a,b)); ts.push_back(ms/20.0);
      }
      double ms = median(ts);
      printf("{\"op\":\"mtp_kv_rollback\",\"tokens\":%d,\"bytes\":%zu,\"us\":%.2f,\"gbps\":%.2f,\"pressure\":%d}\n",
             L, bytes, ms*1000, (double)bytes/1e9/(ms*1e-3), pressure);
      CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
    }
    CK(hipFree(src)); CK(hipFree(dst));
  }
  printf("{\"status\":\"done\"}\n");
  return 0;
}
