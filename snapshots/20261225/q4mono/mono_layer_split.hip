// mono_layer_split.hip — TP2-correct layer halves split at RCCL allreduce boundaries.
// Mixer half: HC(attn combine_and_mix) -> GDN local partial (or HC-only for QSA).
// MLP half:   HC(mlp combine_and_mix on reduced attn_out) -> MoE+Shared local partial.
#include <hip/hip_runtime.h>
#include <cstdint>
#include "mono_runtime.cuh"
#include "hc_seg.inc"
#include "gdn_seg1_m_chain.inc"
#include "moe_seg2_chain.inc"

struct SplitLayerParams {
  q4hcse::Params hc_attn;
  q4mono::Params gdn;
  q4hcse::Params hc_mlp;
  q4ms2::Params moe;
  int M;
};

struct PeerComm {
  unsigned int* hdata;
  int* hflags;
  int rank;
  int gen;
  int enabled;
};

__device__ __forceinline__ unsigned add2bf_dev(unsigned x, unsigned y) {
  unsigned lo=(x&0xffffu), hi=(x>>16), blo=(y&0xffffu), bhi=(y>>16);
  float f0=__uint_as_float(lo<<16)+__uint_as_float(blo<<16);
  float f1=__uint_as_float(hi<<16)+__uint_as_float(bhi<<16);
  unsigned u0=__float_as_uint(f0); u0+=((u0>>16)&1u)+0x7fffu;
  unsigned u1=__float_as_uint(f1); u1+=((u1>>16)&1u)+0x7fffu;
  return ((u0>>16)&0xffffu)|(((u1>>16)&0xffffu)<<16);
}

__device__ __forceinline__ void peer_allreduce_host(unsigned short* bufp, const PeerComm& pc, int n,
                                                    int cta, int tid, int* sc, int* sr) {
  if (!pc.enabled) return;
  const int slot = pc.gen & 1;
  unsigned int* buf = (unsigned int*)bufp;
  const int n2 = n >> 1;
  volatile unsigned int* own = (volatile unsigned int*)(pc.hdata + (size_t)(slot*2 + pc.rank) * 4096);
  volatile unsigned int* peer = (volatile unsigned int*)(pc.hdata + (size_t)(slot*2 + (1 - pc.rank)) * 4096);
  volatile int* myflag = (volatile int*)(pc.hflags + pc.rank*64 + slot*32);
  volatile int* peerflag = (volatile int*)(pc.hflags + (1 - pc.rank)*64 + slot*32);
  int per = (n2 + q4hcse::NCTA - 1) / q4hcse::NCTA;
  int i0 = cta * per, i1 = i0 + per; if (i1 > n2) i1 = n2;
  for (int i = i0 + tid; i < i1; i += q4hcse::NTHR) own[i] = buf[i];
  __threadfence_system();
  q4rt::grid_barrier_auto(sc, sr, cta, q4hcse::NCTA);
  if (cta == 0 && tid == 0) {
    *myflag = pc.gen; __threadfence_system();
    while (*peerflag < pc.gen) {}
    __threadfence_system();
  }
  q4rt::grid_barrier_auto(sc, sr, cta, q4hcse::NCTA);
  for (int i = i0 + tid; i < i1; i += q4hcse::NTHR) {
    unsigned a = buf[i], b = peer[i];
    buf[i] = add2bf_dev(a, b);
  }
  __threadfence_system();
  q4rt::grid_barrier_auto(sc, sr, cta, q4hcse::NCTA);
}

__global__ __launch_bounds__(q4hcse::NTHR, 3)
void hc_only_kernel(q4hcse::Params p, PeerComm pc, int gen) {
  const int cta = blockIdx.x, tid = threadIdx.x;
  if (pc.enabled && p.has_prev) {
    pc.gen = gen;
    peer_allreduce_host((unsigned short*)p.prev_block, pc, p.M * 2048, cta, tid, p.sync_cnt, p.sync_rel);
  }
  q4hcse::hc_seg_body(p, cta, tid);
}

__global__ __launch_bounds__(q4hcse::NTHR, 3)
void hc_gdn_kernel(SplitLayerParams p, PeerComm pc, int gen) {
  const int cta = blockIdx.x, tid = threadIdx.x;
  if (pc.enabled && p.hc_attn.has_prev) {
    pc.gen = gen;
    peer_allreduce_host((unsigned short*)p.hc_attn.prev_block, pc, p.M * 2048, cta, tid, p.hc_attn.sync_cnt, p.hc_attn.sync_rel);
  }
  q4hcse::hc_seg_body(p.hc_attn, cta, tid);
  q4rt::grid_barrier_auto(p.hc_attn.sync_cnt, p.hc_attn.sync_rel, cta, q4hcse::NCTA);
  if (p.gdn.state_bf16) q4mono::gdn_body_dispatch<q4mono::bf16>(p.gdn);
  else q4mono::gdn_body_dispatch<float>(p.gdn);
}

__global__ __launch_bounds__(q4hcse::NTHR, 3)
void hc_moe_kernel(SplitLayerParams p, PeerComm pc, int gen) {
  const int cta = blockIdx.x, tid = threadIdx.x;
  if (pc.enabled) {
    pc.gen = gen;
    peer_allreduce_host((unsigned short*)p.hc_mlp.prev_block, pc, p.M * 2048, cta, tid, p.hc_mlp.sync_cnt, p.hc_mlp.sync_rel);
  }
  q4hcse::hc_seg_body(p.hc_mlp, cta, tid);
  q4rt::grid_barrier_auto(p.hc_mlp.sync_cnt, p.hc_mlp.sync_rel, cta, q4hcse::NCTA);
  q4ms2::moe_seg2_body(p.moe);
}


__global__ void hc_s0_only_kernel(q4hcse::Params p) {
  q4hcse::hc_s0_body(p);
}
__global__ __launch_bounds__(q4hcse::NTHR, 3)
void hc_s2_only_kernel(q4hcse::Params p) {
  q4hcse::hc_s2_row_body(p);
}
extern "C" int q4_hc_s0_launch(const void* ps, void* stream) {
  q4hcse::Params p = *reinterpret_cast<const q4hcse::Params*>(ps);
  if (p.M < 1 || p.M > 4) return -4;
  hc_s0_only_kernel<<<p.M * q4hcse::HC, 256, 0, (hipStream_t)stream>>>(p);
  return (int)hipGetLastError();
}
extern "C" int q4_hc_s2_launch(const void* ps, void* stream) {
  q4hcse::Params p = *reinterpret_cast<const q4hcse::Params*>(ps);
  if (p.M < 1 || p.M > 4) return -4;
  // 2048 outputs / 16 warps per 512-thread block = 128 blocks; grid.y=M rows.
  dim3 grid(128, p.M, 1);
  hc_s2_only_kernel<<<grid, 512, 0, (hipStream_t)stream>>>(p);
  return (int)hipGetLastError();
}
extern "C" int q4_split_hc_launch(const void* ps, void* stream) {
  q4hcse::Params p = *reinterpret_cast<const q4hcse::Params*>(ps);
  if (p.M < 1 || p.M > 4) return -4;
  PeerComm pc = {}; pc.enabled = 0;
  hc_only_kernel<<<q4hcse::NCTA, q4hcse::NTHR, 0, (hipStream_t)stream>>>(p, pc, 0);
  return (int)hipGetLastError();
}
extern "C" int q4_split_hc_ar_launch(const void* ps, const void* pcs, int gen, void* stream) {
  q4hcse::Params p = *reinterpret_cast<const q4hcse::Params*>(ps);
  if (p.M < 1 || p.M > 4) return -4;
  PeerComm pc = *reinterpret_cast<const PeerComm*>(pcs);
  hc_only_kernel<<<q4hcse::NCTA, q4hcse::NTHR, 0, (hipStream_t)stream>>>(p, pc, gen);
  return (int)hipGetLastError();
}
extern "C" int q4_split_gdn_mixer_launch(const void* ps, void* stream) {
  SplitLayerParams p = *reinterpret_cast<const SplitLayerParams*>(ps);
  if (p.M < 1 || p.M > 4) return -4;
  PeerComm pc = {}; pc.enabled = 0;
  hc_gdn_kernel<<<q4hcse::NCTA, q4hcse::NTHR, 0, (hipStream_t)stream>>>(p, pc, 0);
  return (int)hipGetLastError();
}
extern "C" int q4_split_gdn_mixer_ar_launch(const void* ps, const void* pcs, int gen, void* stream) {
  SplitLayerParams p = *reinterpret_cast<const SplitLayerParams*>(ps);
  if (p.M < 1 || p.M > 4) return -4;
  PeerComm pc = *reinterpret_cast<const PeerComm*>(pcs);
  hc_gdn_kernel<<<q4hcse::NCTA, q4hcse::NTHR, 0, (hipStream_t)stream>>>(p, pc, gen);
  return (int)hipGetLastError();
}
extern "C" int q4_split_moe_launch(const void* ps, void* stream) {
  SplitLayerParams p = *reinterpret_cast<const SplitLayerParams*>(ps);
  if (p.M < 1 || p.M > 4 || p.hc_mlp.has_prev != 1) return -4;
  PeerComm pc = {}; pc.enabled = 0;
  hc_moe_kernel<<<q4hcse::NCTA, q4hcse::NTHR, 0, (hipStream_t)stream>>>(p, pc, 0);
  return (int)hipGetLastError();
}
extern "C" int q4_split_moe_ar_launch(const void* ps, const void* pcs, int gen, void* stream) {
  SplitLayerParams p = *reinterpret_cast<const SplitLayerParams*>(ps);
  if (p.M < 1 || p.M > 4 || p.hc_mlp.has_prev != 1) return -4;
  PeerComm pc = *reinterpret_cast<const PeerComm*>(pcs);
  hc_moe_kernel<<<q4hcse::NCTA, q4hcse::NTHR, 0, (hipStream_t)stream>>>(p, pc, gen);
  return (int)hipGetLastError();
}

__global__ void peer_allreduce_kernel(unsigned short* bufp, PeerComm pc, int n) {
  const int tid = threadIdx.x;
  const int slot = pc.gen & 1;
  unsigned int* buf = (unsigned int*)bufp;
  const int n2 = n >> 1;
  volatile unsigned int* own = (volatile unsigned int*)(pc.hdata + (size_t)(slot*2 + pc.rank) * 4096);
  volatile unsigned int* peer = (volatile unsigned int*)(pc.hdata + (size_t)(slot*2 + (1 - pc.rank)) * 4096);
  volatile int* myflag = (volatile int*)(pc.hflags + pc.rank*64 + slot*32);
  volatile int* peerflag = (volatile int*)(pc.hflags + (1 - pc.rank)*64 + slot*32);
  for (int i = tid; i < n2; i += blockDim.x) own[i] = buf[i];
  __syncthreads(); __threadfence_system();
  if (tid == 0) {
    *myflag = pc.gen; __threadfence_system();
    while (*peerflag < pc.gen) {}
    __threadfence_system();
  }
  __syncthreads();
  for (int i = tid; i < n2; i += blockDim.x) { unsigned a = buf[i], b = peer[i]; buf[i] = add2bf_dev(a, b); }
}
extern "C" int q4_peer_allreduce_launch(void* buf, const void* pcs, int n, int gen, void* stream) {
  PeerComm pc = *reinterpret_cast<const PeerComm*>(pcs);
  if (n <= 0 || n > 8192 || (n & 1)) return -4;
  pc.gen = gen;
  peer_allreduce_kernel<<<1, 256, 0, (hipStream_t)stream>>>((unsigned short*)buf, pc, n);
  return (int)hipGetLastError();
}

extern "C" int q4_hc_s0_bench(const void* ps, void* stream, int iters) {
  for (int i = 0; i < iters; ++i) {
    int rc = q4_hc_s0_launch(ps, stream);
    if (rc != 0) return rc;
  }
  return 0;
}
extern "C" int q4_hc_s2_bench(const void* ps, void* stream, int iters) {
  for (int i = 0; i < iters; ++i) {
    int rc = q4_hc_s2_launch(ps, stream);
    if (rc != 0) return rc;
  }
  return 0;
}
