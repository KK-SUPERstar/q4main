// n-gram table placement: how expensive is it to get the 38 GiB of shards onto
// the device, and does a wave-per-row lookup still hold at real scale?
// Prior round measured lookup at 12.5 ns/row on one real shard. That says the
// lookup itself is cheap; it says nothing about placement, which is what
// decides whether a resident-cache design is worth building at all.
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

__global__ void gather_ws(const __half* __restrict__ tab, const int* __restrict__ ids,
                          __half* __restrict__ out, int N, int D) {
  const int WS = warpSize;
  const int i = (int)((blockIdx.x*blockDim.x + threadIdx.x)/WS);
  if (i >= N) return;
  const int lane = threadIdx.x & (WS-1);
  const int PER = D/WS;
  const __half* src = tab + (size_t)ids[i]*D + lane*PER;
  __half* dst = out + (size_t)i*D + lane*PER;
  if (PER == 2) *(__half2*)dst = *(__half2*)src;
  else for (int d = 0; d < PER; ++d) dst[d] = src[d];
}

int main(int argc, char** argv) {
  int dev = (argc > 1) ? atoi(argv[1]) : 0;
  int pressure = (argc > 2 && !strcmp(argv[2], "pressure"));
  CK(hipSetDevice(dev));
  hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, dev));
  printf("{\"op\":\"ngram_device\",\"arch\":\"%s\",\"total_gib\":%.2f,\"free_gib\":%.2f}\n",
         prop.gcnArchName, prop.totalGlobalMem/1073741824.0, 0.0);

  const int D = 128, V = 1250028;         // one real shard
  const size_t shard = (size_t)V*D*2;     // 305 MiB
  const size_t total = (size_t)128*shard; // 38.15 GiB, cannot fit

  // ---- transfer cost, pageable vs pinned, for one shard and for 1 GiB ----
  const size_t sizes[] = {shard, (size_t)1<<30};
  const char* names[] = {"one_shard_305MiB", "1GiB"};
  for (int si = 0; si < 2; ++si) {
    size_t bytes = sizes[si];
    void* d; CK(hipMalloc(&d, bytes));
    // pageable
    {
      std::vector<char> h(bytes, 1);
      CK(hipMemcpy(d, h.data(), bytes, hipMemcpyHostToDevice)); CK(hipDeviceSynchronize());
      for (int i=0;i<3;++i) CK(hipMemcpy(d, h.data(), bytes, hipMemcpyHostToDevice));
      CK(hipDeviceSynchronize());
      hipEvent_t a,b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
      std::vector<double> ts;
      for (int r=0;r<5;++r) {
        CK(hipEventRecord(a)); CK(hipMemcpy(d, h.data(), bytes, hipMemcpyHostToDevice));
        CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
        float ms=0; CK(hipEventElapsedTime(&ms,a,b)); ts.push_back(ms);
      }
      double ms = median(ts);
      printf("{\"op\":\"ngram_h2d\",\"what\":\"%s\",\"mode\":\"pageable\",\"ms\":%.2f,\"gbps\":%.2f,\"pressure\":%d}\n",
             names[si], ms, bytes/1e9/(ms*1e-3), pressure);
      CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
    }
    // pinned
    {
      char* h = nullptr;
      if (hipHostMalloc((void**)&h, bytes, hipHostMallocDefault) == hipSuccess) {
        memset(h, 1, bytes);
        CK(hipMemcpy(d, h, bytes, hipMemcpyHostToDevice)); CK(hipDeviceSynchronize());
        for (int i=0;i<3;++i) CK(hipMemcpy(d, h, bytes, hipMemcpyHostToDevice));
        CK(hipDeviceSynchronize());
        hipEvent_t a,b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
        std::vector<double> ts;
        for (int r=0;r<5;++r) {
          CK(hipEventRecord(a)); CK(hipMemcpy(d, h, bytes, hipMemcpyHostToDevice));
          CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
          float ms=0; CK(hipEventElapsedTime(&ms,a,b)); ts.push_back(ms);
        }
        double ms = median(ts);
        printf("{\"op\":\"ngram_h2d\",\"what\":\"%s\",\"mode\":\"pinned\",\"ms\":%.2f,\"gbps\":%.2f,\"pressure\":%d}\n",
               names[si], ms, bytes/1e9/(ms*1e-3), pressure);
        CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
        hipHostFree(h);
      }
    }
    CK(hipFree(d));
  }
  printf("{\"op\":\"ngram_fit\",\"total_gib\":%.2f,\"device_gib\":%.2f,\"fits\":%d}\n",
         total/1073741824.0, prop.totalGlobalMem/1073741824.0,
         (int)(total < (size_t)prop.totalGlobalMem));

  // ---- lookup at real scale: uniform random ids over the whole shard ----
  __half* tab; CK(hipMalloc(&tab, shard));
  CK(hipMemset(tab, 0, shard));
  const int Ns[] = {1, 64, 512, 4096, 16384};
  for (int ni = 0; ni < 5; ++ni) {
    int N = Ns[ni];
    std::vector<int> ids(N); srand(7); for (auto& v : ids) v = rand()%V;
    int* did; __half* dout;
    CK(hipMalloc(&did, N*4)); CK(hipMalloc(&dout, (size_t)N*D*2));
    CK(hipMemcpy(did, ids.data(), N*4, hipMemcpyHostToDevice));
    int b = 256, wpc = b / prop.warpSize;
    auto run = [&](){ gather_ws<<<(N+wpc-1)/wpc, b>>>(tab, did, dout, N, D); };
    run(); CK(hipDeviceSynchronize());
    for (int i=0;i<10;++i) run(); CK(hipDeviceSynchronize());
    hipEvent_t a,bb; CK(hipEventCreate(&a)); CK(hipEventCreate(&bb));
    std::vector<double> ts;
    for (int r=0;r<9;++r) {
      if (pressure) { void* pd; hipMalloc(&pd, (size_t)512<<20); hipMemset(pd,0,(size_t)512<<20); hipFree(pd); }
      CK(hipEventRecord(a)); for (int i=0;i<20;++i) run();
      CK(hipEventRecord(bb)); CK(hipEventSynchronize(bb));
      float ms=0; CK(hipEventElapsedTime(&ms,a,bb)); ts.push_back(ms/20.0);
    }
    double ms = median(ts);
    printf("{\"op\":\"ngram_lookup_scale\",\"N\":%d,\"us\":%.2f,\"gbps\":%.2f,\"ns_per_row\":%.1f,\"rows_per_us\":%.1f,\"pressure\":%d}\n",
           N, ms*1000, (double)N*D*2/1e9/(ms*1e-3), ms*1e6/N, N/(ms*1000), pressure);
    CK(hipEventDestroy(a)); CK(hipEventDestroy(bb));
    CK(hipFree(did)); CK(hipFree(dout));
  }
  CK(hipFree(tab));
  printf("{\"status\":\"done\"}\n");
  return 0;
}
