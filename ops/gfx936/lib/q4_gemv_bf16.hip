// 通用 Decode GEMV 入口（R06 P2 独立 Decode GEMV 项）
// 复用 q4hc::hc_gemv_kernel 的 kNone epilogue：纯 [M,K]×[K,N] bf16 GEMV，
// fp32 累加、bf16 RNE 存储，M=1..16 小 M decode 专用（非 HC 投影路径）。
#include "q4_hc_gemv.hip"

extern "C" {
int q4_gemv_bf16(const void* A, const void* W, void* C, int M, int K, int N,
                 hipStream_t st) {
  return q4hc::launch<q4hc::Epilogue::kNone>(A, W, C, M, K, N, st);
}
}
