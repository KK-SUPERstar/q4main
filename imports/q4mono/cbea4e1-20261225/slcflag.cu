#include <hip/hip_runtime.h>
#include <cstdint>
__device__ __forceinline__ unsigned ld_sys(const unsigned* p){ unsigned v; asm volatile("global_load_dword %0, %1, off glc slc" : "=v"(v) : "v"((unsigned long long)p) : "memory"); return v; }
__device__ __forceinline__ void st_sys(unsigned* p, unsigned v){ asm volatile("global_store_dword %0, %1, off glc slc" :: "v"((unsigned long long)p), "v"(v) : "memory"); }
__global__ void sf_step(int kind, int* own, const int* peer, int gen, int* obs) {
  if(blockIdx.x!=0||threadIdx.x!=0) return;
  int last=-999;
  if(kind==0){ st_sys((unsigned*)own, gen); for(long i=0;i<5000000L;i++){ last=ld_sys((const unsigned*)peer); if(last>=gen) break; } }
  else { __threadfence_system(); st_sys((unsigned*)own, gen); __threadfence_system(); for(long i=0;i<5000000L;i++){ last=ld_sys((const unsigned*)peer); if(last>=gen) break; } }
  obs[0]=last;
}
extern "C" int sf_launch(int kind, void* own, void* peer, int gen, void* obs, void* stream){ sf_step<<<240,256,0,(hipStream_t)stream>>>(kind,(int*)own,(const int*)peer,gen,(int*)obs); return (int)hipGetLastError(); }
