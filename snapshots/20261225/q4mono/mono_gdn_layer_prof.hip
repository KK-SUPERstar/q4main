// mono_gdn_layer.hip — complete GDN decoder layer persistent chain:
// HC(attn combine_norm+down+up) -> GDN (pre-RCCL) -> HC(mlp combine_norm+down+up) -> MoE+Shared (pre-RCCL)
#include <hip/hip_runtime.h>
#include <cstdint>
#include "mono_runtime.cuh"
#include "hc_seg.inc"
#include "gdn_seg1_m_chunk.inc"
#include "moe_seg2_chain.inc"

struct GdnLayerParams {
  q4hcse::Params hc_attn;
  q4mono::Params gdn;
  q4hcse::Params hc_mlp;
  q4ms2::Params moe;
  int M;
  long long* prof;
};

__global__ __launch_bounds__(q4hcse::NTHR, 1)
void gdn_layer_kernel(GdnLayerParams p) {
  const int cta = blockIdx.x, tid = threadIdx.x;
#define PTR(i) do { if (cta==0 && tid==0 && p.prof) p.prof[i] = clock64(); } while(0)
  PTR(0);
  q4hcse::hc_seg_body(p.hc_attn, cta, tid);
  PTR(1);
  q4rt::grid_barrier_auto(p.hc_attn.sync_cnt, p.hc_attn.sync_rel, cta, q4hcse::NCTA);
  PTR(2);
  if (p.gdn.state_bf16) {
    auto* cs = reinterpret_cast<q4mono::bf16*>(p.gdn.conv_state) + (size_t)p.gdn.slot * p.gdn.conv_stride;
    auto* ss = reinterpret_cast<q4mono::bf16*>(p.gdn.ssm_state) + (size_t)p.gdn.slot * p.gdn.ssm_stride;
    q4mono::body<q4mono::bf16>(p.gdn, cta, tid, cs, ss);
  } else {
    auto* cs = reinterpret_cast<float*>(p.gdn.conv_state) + (size_t)p.gdn.slot * p.gdn.conv_stride;
    auto* ss = reinterpret_cast<float*>(p.gdn.ssm_state) + (size_t)p.gdn.slot * p.gdn.ssm_stride;
    q4mono::body<float>(p.gdn, cta, tid, cs, ss);
  }
  PTR(3);
  q4rt::grid_barrier_auto(p.hc_attn.sync_cnt, p.hc_attn.sync_rel, cta, q4hcse::NCTA);
  PTR(4);
  q4hcse::hc_seg_body(p.hc_mlp, cta, tid);
  PTR(5);
  q4rt::grid_barrier_auto(p.hc_attn.sync_cnt, p.hc_attn.sync_rel, cta, q4hcse::NCTA);
  PTR(6);
  q4ms2::moe_seg2_body(p.moe);
  PTR(7);
}

extern "C" int q4_gdn_layer_launch(const void* ps, void* stream) {
  GdnLayerParams p = *reinterpret_cast<const GdnLayerParams*>(ps);
  if (p.M < 1 || p.M > 4) return -4;
  gdn_layer_kernel<<<q4hcse::NCTA, q4hcse::NTHR, 0, (hipStream_t)stream>>>(p);
  return (int)hipGetLastError();
}

extern "C" int q4_gdn_layer_occupancy() {
  int n = 0;
  hipOccupancyMaxActiveBlocksPerMultiprocessor(&n, gdn_layer_kernel, q4hcse::NTHR, 0);
  return n;
}
