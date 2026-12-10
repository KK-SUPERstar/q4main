// extern "C" shim so the production python layer can call the tuned GEMV through
// ctypes. One entry point, the dispatch stays where it was measured.
#include "gemv_dispatch.h"
#include <cstdio>

extern "C" {

// returns 0 on success, hip error code otherwise. impl_out reports which kernel ran.
int q4_gemv_f16(const void* W, const void* x, void* y, int N, int K, int* impl_out){
  const __half* w = reinterpret_cast<const __half*>(W);
  const __half* xx = reinterpret_cast<const __half*>(x);
  float* yy = reinterpret_cast<float*>(y);
  int impl = q4g::q4g_pick(N, K);
  if(impl_out) *impl_out = impl;
  if(impl < 0) return -1;
  hipError_t e = q4g::q4g_gemv_f16(w, xx, yy, N, K, 0);
  return (int)e;
}

int q4_gemv_pick(int N, int K){ return q4g::q4g_pick(N, K); }

const char* q4_probe(){
  hipDeviceProp_t p; memset(&p,0,sizeof(p));
  if(hipGetDeviceProperties(&p,0)!=hipSuccess) return "none";
  static char buf[128];
  snprintf(buf,sizeof(buf),"{\"arch\":\"%s\",\"wave\":%d,\"cu\":%d}",p.gcnArchName,p.warpSize,p.multiProcessorCount);
  return buf;
}

}
