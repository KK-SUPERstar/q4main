// mono_chain_gdn_moe.hip — persistent chain (GDN segment -> MoE+Shared segment)
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>
#include <math.h>
#include "mono_runtime.cuh"
#include "gdn_seg1_m_chain.inc"
#include "moe_seg2_chain.inc"

__global__ __launch_bounds__(q4ms2::NTHR, 1)
void gdn_moe_chain_kernel(q4mono::Params gp, q4ms2::Params mp) {
  const int cta = blockIdx.x;
  if (gp.state_bf16) {
    auto* cs = reinterpret_cast<q4mono::bf16*>(gp.conv_state) + (size_t)gp.slot * gp.conv_stride;
    auto* ss = reinterpret_cast<q4mono::bf16*>(gp.ssm_state) + (size_t)gp.slot * gp.ssm_stride;
    q4mono::body<q4mono::bf16>(gp, cta, threadIdx.x, cs, ss);
  } else {
    auto* cs = reinterpret_cast<float*>(gp.conv_state) + (size_t)gp.slot * gp.conv_stride;
    auto* ss = reinterpret_cast<float*>(gp.ssm_state) + (size_t)gp.slot * gp.ssm_stride;
    q4mono::body<float>(gp, cta, threadIdx.x, cs, ss);
  }
  q4rt::grid_barrier_auto(mp.sync_cnt, mp.sync_rel, cta, q4ms2::NCTA);
  q4ms2::moe_seg2_body(mp);
}
extern "C" int q4_gdn_moe_chain_launch(const void* g, const void* m, void* stream) {
  q4mono::Params gp = *reinterpret_cast<const q4mono::Params*>(g);
  q4ms2::Params mp = *reinterpret_cast<const q4ms2::Params*>(m);
  if (gp.M != mp.M || gp.M < 1 || gp.M > 4) return -4;
  gdn_moe_chain_kernel<<<q4ms2::NCTA, q4ms2::NTHR, 0, (hipStream_t)stream>>>(gp, mp);
  return (int)hipGetLastError();
}
