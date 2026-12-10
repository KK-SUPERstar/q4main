// N-gram placement: what the decode step actually costs, with the unit bug fixed.
// 38.15 GiB at 12.97 GB/s is 3.16 s, not 50 minutes - that earlier number divided
// GB/s as if it were MB/s. Everything below is measured in the units printed.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <ctime>

#define CK(x) do{ hipError_t e=(x); if(e){printf("ERR %s %s\n",#x,hipGetErrorString(e));exit(1);} }while(0)
static const int VOC=1250028, DIM=128;
static const size_t ROWB = DIM*2;          // 256 B per row
static const size_t SHARD_MB = (size_t)VOC*ROWB;   // 305.2 MB

static double now_us(){ timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e6+t.tv_nsec/1e3; }

__global__ void gather_rows(const __half* T, const int* idx, __half* out, int n){
  int r = blockIdx.x;
  if(r >= n) return;
  const uint4* src = reinterpret_cast<const uint4*>(T + (size_t)idx[r]*DIM);
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)r*DIM);
  for(int i=threadIdx.x; i<DIM*2/16; i+=blockDim.x) dst[i] = src[i];
}

int main(int argc, char** argv){
  int numa_node = argc>1 ? atoi(argv[1]) : -1;
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p,0));
  printf("{\"dev\":\"%s\",\"wave\":%d,\"cu\":%d,\"numa_node\":%d}\n",
         p.gcnArchName,p.warpSize,p.multiProcessorCount,numa_node);

  // ---- capacity, stated correctly ----
  const double shard_gib = SHARD_MB/1073741824.0;
  printf("{\"cap\":{\"shard_MiB\":%.2f,\"shards\":128,\"total_GiB\":%.2f,\"device_GiB\":%.2f,\"fits\":%s}}\n",
         SHARD_MB/1048576.0, shard_gib*128, p.totalGlobalMem/1073741824.0,
         (shard_gib*128*1073741824.0 < p.totalGlobalMem)?"true":"false");
  const double bw = 12.97e9;   // measured pinned H2D, GB/s
  printf("{\"transfer_theory\":{\"GiB\":%.2f,\"GB\":%.2f,\"GBps\":12.97,\"seconds\":%.2f,\"minutes\":%.2f}}\n",
         shard_gib*128, shard_gib*128*1.073741824, shard_gib*128*1.073741824/12.97,
         shard_gib*128*1.073741824/12.97/60);

  // ---- host side lookup, one shard resident in RAM ----
  __half* host = (__half*)malloc(SHARD_MB);
  if(!host){printf("{\"err\":\"host alloc\"}\n");return 1;}
  memset(host, 0x3c, SHARD_MB);
  std::mt19937 rng(5);
  std::uniform_int_distribution<int> U(0,VOC-1);
  for(int N : {1,9,64,512,4096,16384}){
    std::vector<int> idx(N); for(auto& x:idx) x=U(rng);
    std::vector<double> ts;
    for(int rep=0;rep<9;rep++){
      double t0=now_us(); double s=0;
      for(int r=0;r<N;r++) s += (double)__half2float(host[(size_t)idx[r]*DIM]);
      double t1=now_us();
      if(rep>1) ts.push_back(t1-t0);
      if(rep==0) printf("{\"host_lookup\":{\"N\":%d,\"checksum\":%.0f}}\n",N,s);
    }
    std::sort(ts.begin(),ts.end());
    double med=ts[ts.size()/2];
    printf("{\"host_lookup\":{\"N\":%d,\"us\":%.3f,\"ns_per_row\":%.1f,\"rows_per_us\":%.1f,\"GBps\":%.2f}}\n",
           N,med,med*1000.0/N,N/med,(double)N*ROWB/(med*1e-6)/1e9);
  }

  __half *dT,*dout; int* didx;
  CK(hipMalloc(&dT,SHARD_MB)); CK(hipMalloc(&dout,(size_t)16384*ROWB)); CK(hipMalloc(&didx,16384*4));
  __half* pin=nullptr; CK(hipHostMalloc(&pin,SHARD_MB,hipHostMallocDefault));

  // ---- full shard H2D, then the 3.16 s figure is extrapolation only ----
  for(int pass=0;pass<2;pass++){
    double t0=now_us(); CK(hipMemcpy(dT,host,SHARD_MB,hipMemcpyHostToDevice)); CK(hipDeviceSynchronize());
    double t1=now_us();
    printf("{\"h2d_shard\":{\"MiB\":%.1f,\"ms\":%.2f,\"GBps\":%.2f,\"kind\":\"pageable\"}}\n",
           SHARD_MB/1048576.0,(t1-t0)/1000.0, SHARD_MB/((t1-t0)*1e-6)/1e9);
  }
  memcpy(pin,host,SHARD_MB);
  { double t0=now_us(); CK(hipMemcpy(dT,pin,SHARD_MB,hipMemcpyHostToDevice)); CK(hipDeviceSynchronize());
    double t1=now_us();
    printf("{\"h2d_shard\":{\"MiB\":%.1f,\"ms\":%.2f,\"GBps\":%.2f,\"kind\":\"pinned\"}}\n",
           SHARD_MB/1048576.0,(t1-t0)/1000.0, SHARD_MB/((t1-t0)*1e-6)/1e9); }

  // ---- what a decode step actually needs: K rows, and whether they are hot ----
  for(int N : {1,9}){
    std::vector<int> idx(N); for(auto& x:idx) x=U(rng);
    CK(hipMemcpy(didx,idx.data(),N*4,hipMemcpyHostToDevice));
    std::vector<double> ts;
    for(int rep=0;rep<20;rep++){
      double t0=now_us();
      gather_rows<<<N,64>>>(dT,didx,dout,N); CK(hipDeviceSynchronize());
      double t1=now_us(); if(rep>2) ts.push_back(t1-t0);
    }
    std::sort(ts.begin(),ts.end());
    printf("{\"gpu_gather\":{\"N\":%d,\"us\":%.2f}}\n",N,ts[ts.size()/2]);
  }
  // row-at-a-time pinned transfer: 9 rows is 2.25 KiB
  for(int N : {1,9}){
    std::vector<int> idx(N); for(auto& x:idx) x=U(rng);
    CK(hipMemcpy(dT,host,SHARD_MB,hipMemcpyHostToDevice)); CK(hipDeviceSynchronize());
    std::vector<double> ts;
    for(int rep=0;rep<20;rep++){
      double t0=now_us();
      for(int r=0;r<N;r++) CK(hipMemcpy(dT+(size_t)idx[r]*DIM, pin+(size_t)idx[r]*DIM, ROWB, hipMemcpyHostToDevice));
      double t1=now_us(); if(rep>2) ts.push_back(t1-t0);
    }
    std::sort(ts.begin(),ts.end());
    printf("{\"row_h2d\":{\"N\":%d,\"bytes\":%d,\"us\":%.2f,\"per_row_us\":%.2f}}\n",
           N,N*(int)ROWB,ts[ts.size()/2],ts[ts.size()/2]/N);
  }

  hipFree(dT); hipFree(dout); hipFree(didx); CK(hipHostFree(pin)); free(host);
  return 0;
}
