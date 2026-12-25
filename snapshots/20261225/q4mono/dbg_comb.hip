#include <hip/hip_runtime.h>
#include <cstdint>
#include <math.h>
__device__ __forceinline__ float to_f(uint16_t b){return __uint_as_float((uint32_t)b<<16);}
#pragma clang fp contract(off)
__global__ void k(const uint16_t* r,const uint16_t* b,const uint16_t* inj,float* out){
 int i=threadIdx.x; if(i>=1) return;
 float sig=2.f/(1.f+__expf(-(to_f(inj[0])*0.25f)));
 float rv=to_f(r[0]);
 float prod=to_f(b[0])*sig;
 float sep=rv+prod;
 float fm=(float)fmaf(to_f(b[0]),sig,rv);
 out[0]=sig; out[1]=sep; out[2]=fm; out[3]=prod;
}
extern "C" int dbg_comb(const void* r,const void* b,const void* inj,void* o,void* st){k<<<1,1,0,(hipStream_t)st>>>((const uint16_t*)r,(const uint16_t*)b,(const uint16_t*)inj,(float*)o);return 0;}
