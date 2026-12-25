#include <hip/hip_runtime.h>
#include <cstdint>
#include <math.h>
__device__ __forceinline__ float to_f(uint16_t b){return __uint_as_float((uint32_t)b<<16);}
#define LOG2E 0x1.715476p+0f
__global__ void k(const uint16_t* g, float* out, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
  float x=to_f(g[i]);
  float nx=-x;
  out[0*n+i]=1.f/(1.f+__expf(nx));
  out[1*n+i]=1.f/(1.f+expf(nx));
  out[2*n+i]=1.f/(1.f+exp2f(nx*LOG2E));
  out[3*n+i]=__fdiv_rn(1.f, 1.f+__expf(nx));
  out[4*n+i]=__fdiv_rn(1.f, 1.f+exp2f(nx*LOG2E));
  out[5*n+i]=__frcp_rn(1.f+__expf(nx));
  out[6*n+i]=__fdiv_rn(1.f, 1.f+expf(nx));
  out[7*n+i]=1.f/(1.f+__expf(nx*LOG2E*0.6931471805599453f)); // double-ish convert? test
  out[8*n+i]=__fdiv_rn(1.f, 1.f+__builtin_exp2f(nx*LOG2E));
  out[9*n+i]=1.f/(1.f+__builtin_exp2f(nx*LOG2E));
}
extern "C" int test_sig(const void* g,void* out,int n,void* st){
  k<<<(n+255)/256,256,0,(hipStream_t)st>>>((const uint16_t*)g,(float*)out,n); return 0;
}
