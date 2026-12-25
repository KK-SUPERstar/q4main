#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void k(float* out){
  int l=threadIdx.x&63; float v=(float)(l+1);
  float steps[7]; int i=0;
  v += __builtin_amdgcn_update_dpp(0.0f, v, 280, 15, 15, true); steps[i++]=v;
  v += __builtin_amdgcn_update_dpp(0.0f, v, 276, 15, 15, true); steps[i++]=v;
  v += __builtin_amdgcn_update_dpp(0.0f, v, 274, 15, 15, true); steps[i++]=v;
  v += __builtin_amdgcn_update_dpp(0.0f, v, 273, 15, 15, true); steps[i++]=v;
  v += __builtin_amdgcn_update_dpp(v, v, 322, 10, 15, true); steps[i++]=v;
  v += __builtin_amdgcn_update_dpp(0.0f, v, 323, 15, 15, true); steps[i++]=v;
  steps[i++]=__shfl(v,63,64);
  for(int j=0;j<7;j++) out[j*64+l]=steps[j];
}
int main(){float* d; hipMalloc(&d,7*64*4); k<<<1,64>>>(d); float h[7*64]; hipMemcpy(h,d,sizeof(h),hipMemcpyDeviceToHost);
 for(int j=0;j<7;j++){printf("step%d:",j); for(int l:{0,1,7,8,15,16,31,32,47,48,62,63}) printf(" %d=%g",l,h[j*64+l]); printf("\n");} }
