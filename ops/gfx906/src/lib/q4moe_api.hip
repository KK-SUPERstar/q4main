// C entry points for the MoE expert block. Dispatch mirrors what was measured:
// M=1 favours ROWS=1 (one row per CTA), larger M favours ROWS=4.
#define Q4_LIB_MODE 1
#include "../moe/moe_grouped.hip"

extern "C" {

int q4_moe_fused(const void* W, const void* X, void* Y, int E, int N, int K,
                 int M, int rows, hipStream_t st){
  const __half* w = (const __half*)W; const __half* x = (const __half*)X;
  float* y = (float*)Y;
  const int nrb4 = (N + 3) / 4;
  if (rows == 4) {
    switch (M) {
      case 1: moe_fused<1,4><<<E*nrb4,256,0,st>>>(w,x,y,N,K); break;
      case 2: moe_fused<2,4><<<E*nrb4,256,0,st>>>(w,x,y,N,K); break;
      case 4: moe_fused<4,4><<<E*nrb4,256,0,st>>>(w,x,y,N,K); break;
      default: moe_fused<8,4><<<E*nrb4,256,0,st>>>(w,x,y,N,K); break;
    }
  } else {
    switch (M) {
      case 1: moe_fused<1,1><<<E*N,256,0,st>>>(w,x,y,N,K); break;
      case 2: moe_fused<2,1><<<E*N,256,0,st>>>(w,x,y,N,K); break;
      case 4: moe_fused<4,1><<<E*N,256,0,st>>>(w,x,y,N,K); break;
      default: moe_fused<8,1><<<E*N,256,0,st>>>(w,x,y,N,K); break;
    }
  }
  return (int)hipGetLastError();
}

// 1 = rows1 (M=1 best), 4 = rows4
int q4_moe_pick(int M){ return (M <= 1) ? 1 : 4; }

}
