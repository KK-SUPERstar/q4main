#include <hip/hip_runtime.h>
#include <cstdint>
__global__ void pp_volatile(int* own, const int* peer, int iters) {
  if(blockIdx.x!=0||threadIdx.x!=0) return;
  for(int g=1;g<=iters;g++){
    __threadfence_system(); own[0]=g; __threadfence_system();
    while(((volatile int*)peer)[0] < g) {}
    __threadfence_system();
  }
}
__global__ void pp_atomic(int* own, const int* peer, int iters) {
  if(blockIdx.x!=0||threadIdx.x!=0) return;
  for(int g=1;g<=iters;g++){
    __threadfence_system(); atomicExch(own,g); __threadfence_system();
    while(atomicAdd((int*)peer,0) < g) {}
    __threadfence_system();
  }
}
__global__ void pp_hipatomic(int* own, const int* peer, int iters) {
  if(blockIdx.x!=0||threadIdx.x!=0) return;
  for(int g=1;g<=iters;g++){
    __threadfence_system(); __hip_atomic_store(own,g,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
    int v; do { v=__hip_atomic_load(peer,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM);} while(v<g);
    __threadfence_system();
  }
}
extern "C" int pp_launch(int kind, void* own, void* peer, int iters, void* stream){
  if(kind==0) pp_volatile<<<240,256,0,(hipStream_t)stream>>>((int*)own,(const int*)peer,iters);
  else if(kind==1) pp_atomic<<<240,256,0,(hipStream_t)stream>>>((int*)own,(const int*)peer,iters);
  else pp_hipatomic<<<240,256,0,(hipStream_t)stream>>>((int*)own,(const int*)peer,iters);
  return (int)hipGetLastError();
}
