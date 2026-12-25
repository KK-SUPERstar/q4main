// mtp_commit.hip — MTP candidate-state commit for all GDN layers in one launch.
// Candidate slots hold states after verify rows t=0..M-1; commit copies row
// sel=accepted-1 into live committed state.  Rollback = simply do not launch.
#include <hip/hip_runtime.h>
#include <cstdint>

struct MtpCommitParams {
  const void* const* conv_cand;  // [num_layers] each [M, conv_stride]
  const void* const* ssm_cand;   // [num_layers] each [M, ssm_stride]
  void* const* conv_live;        // [num_layers] each [conv_stride]
  void* const* ssm_live;         // [num_layers] each [ssm_stride]
  const int* conv_n;             // [num_layers] elements per slot
  const int* ssm_n;              // [num_layers] elements per slot
  int num_layers;
  int sel;
  int dtype;                     // 0=float32, 1=bf16/16-bit
  const int* sel_dev;            // optional device-side accepted-1 selector (overrides sel)
};

template <typename T>
__global__ __launch_bounds__(256) void mtp_commit_kernel(MtpCommitParams p) {
  const int layer = blockIdx.y;
  if (layer >= p.num_layers) return;
  const int sel = p.sel_dev ? *p.sel_dev : p.sel;
  if (sel < 0 || sel > 3) return;
  const size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  const int nc = p.conv_n[layer], ns = p.ssm_n[layer];
  const T* cc = reinterpret_cast<const T*>(p.conv_cand[layer]) + (size_t)sel * nc;
  T* cl = reinterpret_cast<T*>(p.conv_live[layer]);
  for (size_t i = g; i < (size_t)nc; i += stride) cl[i] = cc[i];
  const T* sc = reinterpret_cast<const T*>(p.ssm_cand[layer]) + (size_t)sel * ns;
  T* sl = reinterpret_cast<T*>(p.ssm_live[layer]);
  for (size_t i = g; i < (size_t)ns; i += stride) sl[i] = sc[i];
}

extern "C" int q4_mtp_commit_launch(const void* ps, int grid_x, void* stream) {
  MtpCommitParams p = *reinterpret_cast<const MtpCommitParams*>(ps);
  if (p.num_layers < 1 || p.num_layers > 64 || (!p.sel_dev && (p.sel < 0 || p.sel > 3))) return -4;
  dim3 grid(grid_x < 1 ? 1 : grid_x, p.num_layers, 1);
  if (p.dtype == 1)
    mtp_commit_kernel<uint16_t><<<grid, 256, 0, (hipStream_t)stream>>>(p);
  else
    mtp_commit_kernel<float><<<grid, 256, 0, (hipStream_t)stream>>>(p);
  return (int)hipGetLastError();
}

extern "C" int q4_mtp_fence_launch(void* stream) {
  // stream ordering already fences device reads; this op ensures the preceding
  // commit is complete before a host-side epoch swap/observation point.
  return (int)hipStreamSynchronize((hipStream_t)stream);
}
