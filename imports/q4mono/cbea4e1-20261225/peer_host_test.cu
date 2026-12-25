#include <hip/hip_runtime.h>
#include <cstdint>
#include "mono_runtime.cuh"
#define NCTA 240
#define NTHR 256
__global__ __launch_bounds__(NTHR,1) void ph_kernel(unsigned short* buf, unsigned short* ld, const unsigned short* pd, int* hflags, int rank, int gen, int n, int* sc, int* sr) {
  const int cta=blockIdx.x, tid=threadIdx.x;
  if (cta==0) {
    const int slot=gen&1;
    unsigned short* myld=ld+(size_t)slot*8192;
    const unsigned short* mypd=pd+(size_t)slot*8192;
    int* own=hflags+rank*64+slot*32;
    int* peer=hflags+(1-rank)*64+slot*32;
    for(int i=tid;i<n;i+=blockDim.x) myld[i]=buf[i];
    __syncthreads(); __threadfence_system();
    if(tid==0){ *(volatile int*)own=gen; __threadfence_system(); while(*(volatile int*)peer < gen){} __threadfence_system(); }
    __syncthreads();
    for(int i=tid;i<n;i+=blockDim.x){ unsigned short a=buf[i]; unsigned short b=((const volatile unsigned short*)mypd)[i]; float f=__uint_as_float((unsigned)a<<16)+__uint_as_float((unsigned)b<<16); unsigned u=__float_as_uint(f); u+=((u>>16)&1u)+0x7fffu; buf[i]=(unsigned short)(u>>16); }
    __syncthreads(); __threadfence_system();
  }
  q4rt::grid_barrier_auto(sc,sr,cta,NCTA);
}
extern "C" int ph_launch(void* buf, void* ld, const void* pd, void* hflags, int rank, int gen, int n, void* sc, void* sr, void* stream) {
  ph_kernel<<<NCTA,NTHR,0,(hipStream_t)stream>>>((unsigned short*)buf,(unsigned short*)ld,(const unsigned short*)pd,(int*)hflags,rank,gen,n,(int*)sc,(int*)sr); return (int)hipGetLastError();
}
