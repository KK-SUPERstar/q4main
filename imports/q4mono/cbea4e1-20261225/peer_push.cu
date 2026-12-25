#include <hip/hip_runtime.h>
#include <cstdint>
#include "mono_runtime.cuh"
#define NCTA 240
#define NTHR 256
using U4 = uint4;
__device__ __forceinline__ unsigned add2bf(unsigned x, unsigned y) {
  unsigned lo=(x&0xffffu), hi=(x>>16), blo=(y&0xffffu), bhi=(y>>16);
  float f0=__uint_as_float(lo<<16)+__uint_as_float(blo<<16);
  float f1=__uint_as_float(hi<<16)+__uint_as_float(bhi<<16);
  unsigned u0=__float_as_uint(f0); u0+=((u0>>16)&1u)+0x7fffu;
  unsigned u1=__float_as_uint(f1); u1+=((u1>>16)&1u)+0x7fffu;
  return ((u0>>16)&0xffffu)|(((u1>>16)&0xffffu)<<16);
}
__global__ __launch_bounds__(NTHR,1) void push_kernel(unsigned short* buf, unsigned short* own_recv, unsigned short* peer_recv, int* hflags, int rank, int gen, int n, int* sc, int* sr) {
  const int cta=blockIdx.x, tid=threadIdx.x;
  if (cta==0) {
    const int slot=gen&1;
    unsigned short* myrecv = own_recv + (size_t)slot*8192;
    unsigned short* peerbuf = peer_recv + (size_t)slot*8192;
    volatile int* myflag = (volatile int*)(hflags + rank*64 + slot*32);
    volatile int* peerflag = (volatile int*)(hflags + (1-rank)*64 + slot*32);
    int n8 = n >> 2;
    unsigned long long* p8 = (unsigned long long*)peerbuf;
    unsigned long long* b8 = (unsigned long long*)buf;
    for(int i=tid;i<n8;i+=blockDim.x) __builtin_nontemporal_store(b8[i], p8+i);
    __syncthreads(); __threadfence_system();
    if(tid==0){ *myflag=gen; __threadfence_system(); while(*peerflag < gen){} __threadfence_system(); }
    __syncthreads();
    unsigned long long* r8 = (unsigned long long*)myrecv;
    for(int i=tid;i<n8;i+=blockDim.x){
      unsigned long long a=b8[i], b=__builtin_nontemporal_load(r8+i);
      unsigned long long r=(unsigned long long)add2bf((unsigned)a,(unsigned)b) | ((unsigned long long)add2bf((unsigned)(a>>32),(unsigned)(b>>32))<<32);
      b8[i]=r;
    }
    __syncthreads(); __threadfence_system();
  }
  q4rt::grid_barrier_auto(sc,sr,cta,NCTA);
}
extern "C" int push_launch(void* buf, void* own_recv, void* peer_recv, void* hflags, int rank, int gen, int n, void* sc, void* sr, void* stream) {
  push_kernel<<<NCTA,NTHR,0,(hipStream_t)stream>>>((unsigned short*)buf,(unsigned short*)own_recv,(unsigned short*)peer_recv,(int*)hflags,rank,gen,n,(int*)sc,(int*)sr); return (int)hipGetLastError();
}
