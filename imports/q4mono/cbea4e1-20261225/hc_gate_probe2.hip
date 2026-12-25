#pragma clang fp contract(off)
#include <hip/hip_runtime.h>
#include <cstdint>
#include <math.h>
__device__ __forceinline__ float to_f(uint16_t b){return __uint_as_float((uint32_t)b<<16);}
__device__ __forceinline__ uint16_t from_f(float f){uint32_t u=__float_as_uint(f);return (uint16_t)((u+0x7FFFu+((u>>16)&1u))>>16);}
__device__ __forceinline__ float sig_mode(float g,int mode){
  float e;
  if(mode==0) e=exp2f(-g*1.4426950408889634f);
  else if(mode==1) e=exp2f(__fmul_rn(-g,1.4426950408889634f));
  else e=__expf(-g);
  float den=1.f+e;
  float r;
  if(mode==0) r=1.f/den;
  else if(mode==1) r=1.f/den;
  else r=__fdividef(1.f,den);
  return r;
}
__global__ void hc_gate_probe2(const uint16_t* gate, const uint16_t* xn, uint16_t* out, int M, int D, int mode){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=M*D) return;
  int m=i/D, j=i%D;
  float acc=0.f;
  for(int s=0;s<4;s++){
    float g=to_f(gate[(size_t)m*4*D + s*D + j]);
    float x=to_f(xn[(size_t)m*4*D + s*D + j]);
    acc += sig_mode(g,mode)*x;
  }
  out[i]=from_f(acc*0.25f);
}
extern "C" int hc_gate_probe2_launch(const void* gate,const void* xn,void* out,int M,int D,int mode,void* st){
  int n=M*D; int blocks=(n+255)/256;
  hc_gate_probe2<<<blocks,256,0,(hipStream_t)st>>>((const uint16_t*)gate,(const uint16_t*)xn,(uint16_t*)out,M,D,mode);
  return (int)hipGetLastError();
}
