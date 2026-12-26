#include "qsa_prepare.hip"
#include "hc_seg.inc"
__global__ __launch_bounds__(q4hcse::NTHR, 1)
void qsa_hc_prep_fused_kernel(q4hcse::Params hc, q4qsap::Params pp) {
  const int cta = blockIdx.x, tid = threadIdx.x;
  q4hcse::hc_seg_body(hc, cta, tid);
  q4rt::grid_barrier_auto(hc.sync_cnt, hc.sync_rel, cta, q4hcse::NCTA);
  q4qsap::prepare_body_dispatch(pp, cta, tid);
}
extern "C" int q4_qsa_hc_prep_launch(const void* hcs, const void* pps, void* stream) {
  q4hcse::Params hc = *reinterpret_cast<const q4hcse::Params*>(hcs);
  q4qsap::Params pp = *reinterpret_cast<const q4qsap::Params*>(pps);
  if (hc.M < 1 || hc.M > 4 || pp.M < 1 || pp.M > 4 || hc.M != pp.M || pp.page_size < 1) return -4;
  qsa_hc_prep_fused_kernel<<<q4hcse::NCTA, q4hcse::NTHR, 0, (hipStream_t)stream>>>(hc, pp);
  return (int)hipGetLastError();
}
