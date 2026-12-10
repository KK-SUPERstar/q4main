// C entry points for the GDN block. The tuned kernels stay in gdn_ops.hip; this
// only exposes them, so there is one implementation and no copy to drift.
#define Q4_LIB_MODE 1
#include "../gdn/gdn_ops.hip"

extern "C" {

// decode: S[hv][D][D] fp32 state, v2 semantics. split=4 is the measured winner.
int q4_gdn_decode(const void* S, const void* q, const void* k, const void* v,
                  const void* beta, const void* g, void* o, int Hv, int Hk, int D,
                  int block, hipStream_t st){
  if (block != 128 && block != 256) return -2;
  if (block == 128)
    gdn_decode_v3<4><<<Hv*4, 128, sizeof(float)*3*D, st>>>(
        (const float*)S,(const float*)q,(const float*)k,(const float*)v,
        (const float*)beta,(const float*)g,(float*)o,Hv,Hk,D);
  else
    gdn_decode_v2<<<Hv, 256, sizeof(float)*3*D, st>>>(
        (const float*)S,(const float*)q,(const float*)k,(const float*)v,
        (const float*)beta,(const float*)g,(float*)o,Hv,Hk,D);
  return (int)hipGetLastError();
}

// conv1d prefill, T tokens, C channels, K taps
int q4_gdn_conv1d(const void* x, const void* w, const void* b, void* y,
                  int T, int C, int K, hipStream_t st){
  conv1d_prefill_v1<<<dim3((C+255)/256, T), 256, 0, st>>>(
      (const __half*)x,(const __half*)w,(const __half*)b,(__half*)y,T,C,K);
  return (int)hipGetLastError();
}

}
