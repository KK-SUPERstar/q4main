#include <hip/hip_runtime.h>
#include <cstdint>
#include <math.h>
__device__ __forceinline__ float to_f(uint16_t b){return __uint_as_float((uint32_t)b<<16);}
__global__ void k(const uint16_t* x,float* a,float* b,int n){
 int i=threadIdx.x; if(i>=n) return;
 float v=to_f(x[i])*0.25f;
 a[i]=2.f/(1.f+__expf(-v));
 b[i]=2.f/(1.f+expf(-v));
}
extern "C" int dbg_sig(const void* x,void* a,void* b,int n,void* st){
 k<<<1,64,0,(hipStream_t)st>>>((const uint16_t*)x,(float*)a,(float*)b,n); return 0;
}
