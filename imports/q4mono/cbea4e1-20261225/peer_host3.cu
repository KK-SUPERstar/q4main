#include <hip/hip_runtime.h>
#include <cstdint>
#include "mono_runtime.cuh"
#define NCTA 240
#define NTHR 256
__device__ __forceinline__ unsigned add2bf(unsigned x, unsigned y) {
  unsigned lo=(x&0xffffu), hi=(x>>16), blo=(y&0xffffu), bhi=(y>>16);
  float f0=__uint_as_float(lo<<16)+__uint_as_float(blo<<16);
  float f1=__uint_as_float(hi<<16)+__uint_as_float(bhi<<16);
  unsigned u0=__float_as_uint(f0); u0+=((u0>>16)&1u)+0x7fffu;
  unsigned u1=__float_as_uint(f1); u1+=((u1>>16)&1u)+0x7fffu;
  return ((u0>>16)&0xffffu)|(((u1>>16)&0xffffu)<<16);
}
__global__ __launch_bounds__(NTHR,1) void ph3_kernel(unsigned int* buf, unsigned int* hdata, int* hflags, int rank, int gen, int n2, int* sc, int* sr) {
  const int cta=blockIdx.x, tid=threadIdx.x;
  const int slot=gen&1;
  volatile unsigned int* own=(volatile unsigned int*)(hdata+(size_t)(slot*2+rank)*4096);
  volatile unsigned int* peer=(volatile unsigned int*)(hdata+(size_t)(slot*2+(1-rank))*4096);
  volatile int* myflag=(volatile int*)(hflags+rank*64+slot*32);
  volatile int* peerflag=(volatile int*)(hflags+(1-rank)*64+slot*32);
  int per=(n2+NCTA-1)/NCTA; int i0=cta*per; int i1=i0+per; if(i1>n2) i1=n2;
  for(int i=i0+tid;i<i1;i+=NTHR) own[i]=buf[i];
  __threadfence_system();
  q4rt::grid_barrier_auto(sc,sr,cta,NCTA);
  if(cta==0&&tid==0){ *myflag=gen; __threadfence_system(); while(*peerflag<gen){} __threadfence_system(); }
  q4rt::grid_barrier_auto(sc,sr,cta,NCTA);
  for(int i=i0+tid;i<i1;i+=NTHR){ unsigned a=buf[i], b=peer[i]; buf[i]=add2bf(a,b); }
  __threadfence_system();
  q4rt::grid_barrier_auto(sc,sr,cta,NCTA);
}
extern "C" int ph3_launch(void* buf, void* hdata, void* hflags, int rank, int gen, int n2, void* sc, void* sr, void* stream) {
  ph3_kernel<<<NCTA,NTHR,0,(hipStream_t)stream>>>((unsigned int*)buf,(unsigned int*)hdata,(int*)hflags,rank,gen,n2,(int*)sc,(int*)sr); return (int)hipGetLastError();
}
