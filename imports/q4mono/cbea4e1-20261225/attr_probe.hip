#include <hip/hip_runtime.h>
#include <cstdio>
#include "mono_layer_split.hip"
int main(){
  hipFuncAttributes a;
  hipFuncGetAttributes(&a, (const void*)hc_moe_kernel);
  printf("sharedSizeBytes=%zu constSizeBytes=%zu localSizeBytes=%zu numRegs=%d maxThreads=%d\n",
         a.sharedSizeBytes, a.constSizeBytes, a.localSizeBytes, a.numRegs, a.maxThreadsPerBlock);
  int occ=0; hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, (const void*)hc_moe_kernel, 512, 0); printf("occupancy_blocks_per_cu=%d\n", occ);
  hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
  printf("sharedMemPerBlock=%zu maxSharedMemoryPerMultiProcessor=%zu multiProcessorCount=%d warpSize=%d\n",
         p.sharedMemPerBlock, p.maxSharedMemoryPerMultiProcessor, p.multiProcessorCount, p.warpSize);
  return 0;
}
