#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <du_mma.h>
using namespace du::dumma;
__global__ void wave_loop_kernel(const __hip_bfloat16* X, const __hip_bfloat16* W, float* out, int reps) {
  const int tid = threadIdx.x, wave64 = tid >> 6, lane64 = tid & 63;
  const int slot = wave64 & 3, wgroup = wave64 >> 2;
  __shared__ __align__(16) unsigned char sm[4][1024];
  for (int round = 0; round < 2; ++round) {
    const bool active = (wgroup == round);
    __hip_bfloat16* sA = reinterpret_cast<__hip_bfloat16*>(sm[slot]);
    __hip_bfloat16* sB = sA + 256;
    float* sC = reinterpret_cast<float*>(sm[slot]);
    DUFragment<accumulator,16,16,16,float> acc;
    if (active) {
      for (int t = 0; t < 4; ++t) sA[lane64 + t*64] = __float2bfloat16(0.f);
      du_fill_fragment(acc, 0.f);
    }
    for (int k0 = 0; k0 < 2048; k0 += 16) {
      if (active) {
        for (int t = 0; t < 4; ++t) { int idx = lane64 + t*64; int r = idx >> 4, c = idx & 15; sB[r*16+c] = W[(size_t)c*2048 + k0 + r]; }
        if (lane64 < 16) sA[lane64] = X[k0 + lane64];
      }
      __syncthreads();
      if (active) {
        DUFragment<matrix_a,16,16,16,__hip_bfloat16,row_major> fa;
        DUFragment<matrix_b,16,16,16,__hip_bfloat16,row_major> fb;
        du_load_matrix_sync(fa, sA, 16); du_load_matrix_sync(fb, sB, 16);
        du_mma_sync(acc, fa, fb, acc);
      }
      __syncthreads();
    }
    if (active) du_store_matrix_sync(sC, acc, 16, mem_row_major);
    __syncthreads();
    if (active && lane64 < 16) out[blockIdx.x*256 + slot*16 + lane64] = sC[lane64];
    __syncthreads();
  }
}
extern "C" int wave_loop_probe(const void* X, const void* W, void* out, hipStream_t s) {
  wave_loop_kernel<<<96, 512, 0, s>>>((const __hip_bfloat16*)X, (const __hip_bfloat16*)W, (float*)out, 1);
  return (int)hipGetLastError();
}
