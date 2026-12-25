#include <hip/hip_runtime.h>
#include <cstdint>
__device__ int g_obs;
__global__ void pp_step(int kind, int* own, const int* peer, int gen, int* obs) {
  if(blockIdx.x!=0||threadIdx.x!=0) return;
  int last=-999;
  if(kind==0){ __threadfence_system(); own[0]=gen; __threadfence_system(); for(long i=0;i<200000L;i++){ last=((volatile int*)peer)[0]; if(last>=gen) break; } }
  else if(kind==1){ __threadfence_system(); atomicExch(own,gen); __threadfence_system(); for(long i=0;i<200000L;i++){ last=atomicAdd((int*)peer,0); if(last>=gen) break; } }
  else { __threadfence_system(); __hip_atomic_store(own,gen,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM); for(long i=0;i<200000L;i++){ last=__hip_atomic_load(peer,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM); if(last>=gen) break; } __threadfence_system(); }
  obs[0]=last;
}
extern "C" int pp_step_launch(int kind, void* own, void* peer, int gen, void* obs, void* stream){
  pp_step<<<240,256,0,(hipStream_t)stream>>>(kind,(int*)own,(const int*)peer,gen,(int*)obs); return (int)hipGetLastError();
}
