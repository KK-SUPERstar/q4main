#include <hip/hip_runtime.h>
#include "mono_runtime.cuh"
__global__ void bench(int* c, int* r, int n) {
  int cta=blockIdx.x;
  for (int i=0;i<n;++i) q4rt::grid_barrier_auto(c,r,cta,gridDim.x);
}
extern "C" int run_bench(int* c, int* r, int n, int ncta, void* s) {
  bench<<<ncta, 512, 0, (hipStream_t)s>>>(c,r,n); return (int)hipGetLastError();
}
