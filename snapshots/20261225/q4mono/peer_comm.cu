#include <hip/hip_runtime.h>
#include <cstdint>
__global__ void peer_test_kernel(uint16_t* buf, uint16_t* ld, const uint16_t* pd, int* lf, const int* pf, int gen, int n) {
  int tid = threadIdx.x;
  for (int i=tid;i<n;i+=blockDim.x) ld[i]=buf[i];
  __syncthreads();
  if (tid==0) {
    __threadfence_system();
    __hip_atomic_store((int*)lf, gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    int v;
    do { v = __hip_atomic_load((int*)pf, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM); } while (v < gen);
    __threadfence_system();
  }
  __syncthreads();
  for (int i=tid;i<n;i+=blockDim.x) {
    float a = __uint_as_float((uint32_t)buf[i]<<16) + __uint_as_float((uint32_t)pd[i]<<16);
    uint32_t u=__float_as_uint(a); u += ((u>>16)&1)+0x7fffu; buf[i]=(uint16_t)(u>>16);
  }
}
extern "C" int peer_test_launch(uint16_t* buf, uint16_t* ld, const uint16_t* pd, int* lf, const int* pf, int gen, int n, void* stream) {
  peer_test_kernel<<<1,256,0,(hipStream_t)stream>>>(buf,ld,pd,lf,pf,gen,n);
  return (int)hipGetLastError();
}
