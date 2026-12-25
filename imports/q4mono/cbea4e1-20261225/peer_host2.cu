#include <hip/hip_runtime.h>
#include <cstdint>
#include "mono_runtime.cuh"
#define NCTA 240
#define NTHR 256
__global__ __launch_bounds__(NTHR,1) void ph2_kernel(unsigned short* buf, unsigned short* hdata, int* hflags, int rank, int gen, int n, int* sc, int* sr) {
  const int cta=blockIdx.x, tid=threadIdx.x;
  if (cta==0) {
    const int slot=gen&1;
    volatile unsigned short* own = (volatile unsigned short*)(hdata + (size_t)(slot*2 + rank)*8192);
    volatile unsigned short* peer = (volatile unsigned short*)(hdata + (size_t)(slot*2 + (1-rank))*8192);
    volatile int* myflag = (volatile int*)(hflags + rank*64 + slot*32);
    volatile int* peerflag = (volatile int*)(hflags + (1-rank)*64 + slot*32);
    int n4 = n >> 3;
    struct alignas(16) U4 { unsigned x,y,z,w; };
    volatile U4* own4 = (volatile U4*)own;
    volatile U4* peer4 = (volatile U4*)peer;
    U4* buf4 = (U4*)buf;
    for(int i=tid;i<n4;i+=blockDim.x){ U4 t=buf4[i]; own4[i].x=t.x; own4[i].y=t.y; own4[i].z=t.z; own4[i].w=t.w; }
    __syncthreads(); __threadfence_system();
    if(tid==0){ *myflag=gen; __threadfence_system(); while(*peerflag < gen){} __threadfence_system(); }
    __syncthreads();
    for(int i=tid;i<n4;i+=blockDim.x){
      U4 a=buf4[i]; U4 b; b.x=peer4[i].x; b.y=peer4[i].y; b.z=peer4[i].z; b.w=peer4[i].w;
      auto add2=[](unsigned x, unsigned y){
        unsigned lo=(x&0xffffu), hi=(x>>16);
        unsigned blo=(y&0xffffu), bhi=(y>>16);
        float f0=__uint_as_float(lo<<16)+__uint_as_float(blo<<16);
        float f1=__uint_as_float(hi<<16)+__uint_as_float(bhi<<16);
        unsigned u0=__float_as_uint(f0); u0+=((u0>>16)&1u)+0x7fffu;
        unsigned u1=__float_as_uint(f1); u1+=((u1>>16)&1u)+0x7fffu;
        return ((u0>>16)&0xffffu)|(((u1>>16)&0xffffu)<<16);
      };
      U4 r; r.x=add2(a.x,b.x); r.y=add2(a.y,b.y); r.z=add2(a.z,b.z); r.w=add2(a.w,b.w); buf4[i]=r;
    }
    __syncthreads(); __threadfence_system();
  }
  q4rt::grid_barrier_auto(sc,sr,cta,NCTA);
}
extern "C" int ph2_launch(void* buf, void* hdata, void* hflags, int rank, int gen, int n, void* sc, void* sr, void* stream) {
  ph2_kernel<<<NCTA,NTHR,0,(hipStream_t)stream>>>((unsigned short*)buf,(unsigned short*)hdata,(int*)hflags,rank,gen,n,(int*)sc,(int*)sr); return (int)hipGetLastError();
}
