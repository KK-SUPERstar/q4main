#include <hip/hip_runtime.h>
#include <cstdint>
#include "mono_runtime.cuh"
#define NCTA 240
#define NTHR 256
struct PC { unsigned short* data; const unsigned short* peer_data; int* flags; const int* peer_flags; int gen; int enabled; };
__global__ __launch_bounds__(NTHR,1) void ar_kernel(unsigned short* buf, PC pc, int gen, int n, int* sc, int* sr) {
  const int cta=blockIdx.x, tid=threadIdx.x;
  if (cta==0) {
    const int slot=gen&1; unsigned short* ld=pc.data+(size_t)slot*8192; const unsigned short* pd=pc.peer_data+(size_t)slot*8192;
    int* lf=pc.flags+slot; const int* pf=pc.peer_flags+slot;
    for(int i=tid;i<n;i+=blockDim.x) ld[i]=buf[i];
    __syncthreads(); __threadfence_system();
    if(tid==0){ __threadfence_system(); atomicExch(lf,gen); int v; do{v=atomicAdd((int*)pf,0);}while(v<gen); __threadfence_system(); }
    __syncthreads();
    for(int i=tid;i<n;i+=blockDim.x){ unsigned short a=buf[i]; unsigned short b=((const volatile unsigned short*)pd)[i]; float f=__uint_as_float((unsigned)a<<16)+__uint_as_float((unsigned)b<<16); unsigned u=__float_as_uint(f); u+=((u>>16)&1u)+0x7fffu; buf[i]=(unsigned short)(u>>16); }
    __syncthreads(); __threadfence_system();
  }
  q4rt::grid_barrier_auto(sc,sr,cta,NCTA);
}
__global__ __launch_bounds__(NTHR,1) void bar_kernel(int* sc, int* sr) {
  q4rt::grid_barrier_auto(sc,sr,blockIdx.x,NCTA);
}
__global__ __launch_bounds__(NTHR,1) void ar_nobar_kernel(unsigned short* buf, PC pc, int gen, int n) {
  if (blockIdx.x != 0) return;
  const int tid=threadIdx.x; const int slot=gen&1; unsigned short* ld=pc.data+(size_t)slot*8192; const unsigned short* pd=pc.peer_data+(size_t)slot*8192;
  int* lf=pc.flags+slot; const int* pf=pc.peer_flags+slot;
  for(int i=tid;i<n;i+=blockDim.x) ld[i]=buf[i];
  __syncthreads(); __threadfence_system();
  if(tid==0){ __threadfence_system(); atomicExch(lf,gen); int v; do{v=atomicAdd((int*)pf,0);}while(v<gen); __threadfence_system(); }
  __syncthreads();
  for(int i=tid;i<n;i+=blockDim.x){ unsigned short a=buf[i]; unsigned short b=((const volatile unsigned short*)pd)[i]; float f=__uint_as_float((unsigned)a<<16)+__uint_as_float((unsigned)b<<16); unsigned u=__float_as_uint(f); u+=((u>>16)&1u)+0x7fffu; buf[i]=(unsigned short)(u>>16); }
}
extern "C" int ar_nobar_launch(void* buf, const void* pcs, int gen, int n, void* stream) {
  PC pc=*reinterpret_cast<const PC*>(pcs); ar_nobar_kernel<<<240,NTHR,0,(hipStream_t)stream>>>((unsigned short*)buf,pc,gen,n); return (int)hipGetLastError();
}
extern "C" int ar_launch(void* buf, const void* pcs, int gen, int n, void* sc, void* sr, void* stream) {
  PC pc=*reinterpret_cast<const PC*>(pcs); ar_kernel<<<NCTA,NTHR,0,(hipStream_t)stream>>>((unsigned short*)buf,pc,gen,n,(int*)sc,(int*)sr); return (int)hipGetLastError();
}
extern "C" int bar_launch(void* sc, void* sr, void* stream) { bar_kernel<<<NCTA,NTHR,0,(hipStream_t)stream>>>((int*)sc,(int*)sr); return (int)hipGetLastError(); }
