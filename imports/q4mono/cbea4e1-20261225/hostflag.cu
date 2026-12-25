#include <hip/hip_runtime.h>
#include <cstdint>
__global__ void hf_step(int kind, int* flags, int rank, int gen, int* obs) {
  if(blockIdx.x!=0||threadIdx.x!=0) return;
  int slot = gen & 1;
  int* own = flags + rank*64 + slot*32;
  int* peer = flags + (1-rank)*64 + slot*32;
  int last=-999;
  if(kind==0){
    __threadfence_system(); *((volatile int*)own)=gen; __threadfence_system();
    for(long i=0;i<5000000L;i++){ last=((volatile int*)peer)[0]; if(last>=gen) break; }
  } else {
    __threadfence_system(); atomicExch(own,gen); __threadfence_system();
    for(long i=0;i<5000000L;i++){ last=atomicAdd(peer,0); if(last>=gen) break; }
  }
  obs[0]=last;
}
__global__ void hf_pingpong(int kind, int* flags, int rank, int iters) {
  if(blockIdx.x!=0||threadIdx.x!=0) return;
  int* own = flags + rank*64 + 0;
  int* peer = flags + (1-rank)*64 + 0;
  for(int g=1;g<=iters;g++){
    if(kind==0){
      __threadfence_system(); *((volatile int*)own)=g; __threadfence_system();
      while(((volatile int*)peer)[0] < g) {}
      __threadfence_system();
    } else {
      __threadfence_system(); atomicExch(own,g); __threadfence_system();
      while(atomicAdd(peer,0) < g) {}
      __threadfence_system();
    }
  }
}
extern "C" int hf_step_launch(int kind, void* flags, int rank, int gen, void* obs, void* stream){
  hf_step<<<240,256,0,(hipStream_t)stream>>>(kind,(int*)flags,rank,gen,(int*)obs); return (int)hipGetLastError();
}
extern "C" int hf_pp_launch(int kind, void* flags, int rank, int iters, void* stream){
  hf_pingpong<<<1,1,0,(hipStream_t)stream>>>(kind,(int*)flags,rank,iters); return (int)hipGetLastError();
}
