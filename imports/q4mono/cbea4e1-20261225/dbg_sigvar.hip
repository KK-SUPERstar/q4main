#include <hip/hip_runtime.h>
#include <cstdint>
#include <math.h>
__device__ __forceinline__ float to_f(uint16_t b){return __uint_as_float((uint32_t)b<<16);}
__global__ void k(const uint16_t* inj, float* out, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
  float v=to_f(inj[i])*0.25f;
  out[0*n+i]=2.f/(1.f+expf(-v));
  out[1*n+i]=2.f/(1.f+__expf(-v));
  out[2*n+i]=2.f/(1.f+exp2f(-v*1.4426950408889634f));
  out[3*n+i]=2.f*__frcp_rn(1.f+__expf(-v));
  out[4*n+i]=__fdividef(2.f, 1.f+__expf(-v));
  out[5*n+i]=2.f/(1.f+__expf(-v*1.4426950408889634f)); // expf takes natural; this is wrong but test
}
extern "C" int dbg_sigvar(const void* inj,void* out,int n,void* st){
  k<<<(n+255)/256,256,0,(hipStream_t)st>>>((const uint16_t*)inj,(float*)out,n); return 0;
}
