#include <hip/hip_runtime.h>
#include <cstdint>
#include <math.h>
__device__ __forceinline__ float to_f(uint16_t b){return __uint_as_float((uint32_t)b<<16);}
__device__ __forceinline__ uint16_t from_f(float f){uint32_t u=__float_as_uint(f);return (uint16_t)((u+0x7FFFu+((u>>16)&1u))>>16);}
__device__ __forceinline__ float sigmoid_acc(float x){return 1.f/(1.f+expf(-x));}
__device__ __forceinline__ float sigmoid_fast(float x){return 1.f/(1.f+__expf(-x));}
__global__ void hc_up_kernel(const uint16_t* __restrict__ lora, const uint16_t* __restrict__ wup, uint16_t* __restrict__ up,
                             int M, int K, int N, int nthreads){
  int lane=threadIdx.x&31; int wid=(blockIdx.x*blockDim.x+threadIdx.x)>>5; int nwarps=(gridDim.x*blockDim.x)>>5;
  for(int task=wid; task<M*N; task+=nwarps){
    int m=task/N, n=task%N;
    const uint16_t* a=lora+(size_t)m*K; const uint16_t* w=wup+(size_t)n*K;
    if(lane < (K>>3)){
      uint4 av=*reinterpret_cast<const uint4*>(a+(lane<<3));
      uint4 wv=*reinterpret_cast<const uint4*>(w+(lane<<3));
      const uint16_t* ap=reinterpret_cast<const uint16_t*>(&av); const uint16_t* wp=reinterpret_cast<const uint16_t*>(&wv);
      float a0=0.f,a1=0.f;
      a0=fmaf(to_f(ap[0]),to_f(wp[0]),a0); a1=fmaf(to_f(ap[1]),to_f(wp[1]),a1);
      a0=fmaf(to_f(ap[2]),to_f(wp[2]),a0); a1=fmaf(to_f(ap[3]),to_f(wp[3]),a1);
      a0=fmaf(to_f(ap[4]),to_f(wp[4]),a0); a1=fmaf(to_f(ap[5]),to_f(wp[5]),a1);
      a0=fmaf(to_f(ap[6]),to_f(wp[6]),a0); a1=fmaf(to_f(ap[7]),to_f(wp[7]),a1);
      float v=a0+a1;
#pragma unroll
      for(int off=16;off>0;off>>=1) v+=__shfl_down(v,off,32);
      if(lane==0) up[(size_t)m*N+n]=from_f(v);
    }
  }
}
__global__ void hc_gate_probe(const uint16_t* gate, const uint16_t* xn, uint16_t* out, int M, int D, int mode){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=M*D) return;
  int m=i/D, j=i%D;
  float acc=0.f;
  for(int s=0;s<4;s++){
    float g=to_f(gate[(size_t)m*4*D + s*D + j]);
    float x=to_f(xn[(size_t)m*4*D + s*D + j]);
    float sig = (mode<2)?sigmoid_acc(g):sigmoid_fast(g);
    acc += sig*x;
  }
  if(mode==0||mode==2) out[i]=from_f(acc*0.25f);
  else out[i]=from_f(acc/4.f);
}
extern "C" int hc_up_probe_launch(const void* lora,const void* wup,void* up,int M,int K,int N,void* st){
  int warps=M*N; int threads=256; int blocks=(warps+7)/8; if(blocks>1024) blocks=1024;
  hc_up_kernel<<<blocks,threads,0,(hipStream_t)st>>>((const uint16_t*)lora,(const uint16_t*)wup,(uint16_t*)up,M,K,N,M*N);
  return (int)hipGetLastError();
}
extern "C" int hc_gate_probe_launch(const void* gate,const void* xn,void* out,int M,int D,int mode,void* st){
  int n=M*D; int blocks=(n+255)/256;
  hc_gate_probe<<<blocks,256,0,(hipStream_t)st>>>((const uint16_t*)gate,(const uint16_t*)xn,(uint16_t*)out,M,D,mode);
  return (int)hipGetLastError();
}
