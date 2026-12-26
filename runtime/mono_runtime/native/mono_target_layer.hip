// mono_target_layer.hip — Mono Target Layer full-layer execution candidate.
// Reuses Mono L15 verified HC/GDN/MoE device bodies and adds:
//   * device-side monotonic PeerComm generation (CUDA Graph replay safe)
//   * in-kernel TP2 peer allreduce at mixer->mlp and mlp->next_layer boundaries
//   * complete single-layer entry: GDN 2 kernels; QSA 4 mixer kernels + fused HC/MoE AR kernel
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
  int gen;      // legacy field kept for ABI compatibility
  int enabled;
};

// P2P/IPC allreduce state: each rank owns a device staging buffer:
//   [slot0: stride u32][slot1: stride u32][epoch: int][flag0: int][flag1: int][pad...]
// peer_stage / peer_flags are the peer rank's buffer mapped via hipIpcOpenMemHandle.
struct PeerCommIPC {
  unsigned int* my_stage;
  unsigned int* peer_stage;
  int rank;
  int enabled;
  int stride;   // uint32 words per slot (>= n/2; 4096 covers M<=4)
};

__device__ __forceinline__ unsigned add2bf_dev(unsigned x, unsigned y) {
  unsigned lo=(x&0xffffu), hi=(x>>16), blo=(y&0xffffu), bhi=(y>>16);
  float f0=__uint_as_float(lo<<16)+__uint_as_float(blo<<16);
  float f1=__uint_as_float(hi<<16)+__uint_as_float(bhi<<16);
  unsigned u0=__float_as_uint(f0); u0+=((u0>>16)&1u)+0x7fffu;
  unsigned u1=__float_as_uint(f1); u1+=((u1>>16)&1u)+0x7fffu;
  return ((u0>>16)&0xffffu)|(((u1>>16)&0xffffu)<<16);
}

// Graph-replay-safe peer allreduce over shared host pinned memory.
// Epoch lives in device-visible host-pinned hflags area (offset +60 ints per rank),
// incremented inside the kernel. No host-side gen argument is needed, so a captured
// CUDA Graph replay advances epoch each time and never reuses stale peer data.
__device__ __noinline__ void peer_allreduce_dev(unsigned short* bufp, const PeerComm& pc, int n,
                                                    int cta, int tid, int* sc, int* sr) {
  if (!pc.enabled) return;
  volatile int* myepoch = (volatile int*)(pc.hflags + pc.rank * 64 + 60);
  const int g = *myepoch + 1;
  const int slot = g & 1;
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
    *myepoch = g;
    *myflag = g;
    __threadfence_system();
    while (*peerflag < g) {}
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


// Fast graph-replay-safe in-kernel allreduce over peer-mapped GPU memory (IPC).
// Device-local epoch + double-buffered staging slots; epoch advances inside kernel
// so CUDA Graph replay never reuses stale peer data.
__device__ __noinline__ void peer_allreduce_ipc(unsigned short* bufp, const PeerCommIPC& pc, int n,
                                                   int cta, int tid, int* sc, int* sr) {
  if (!pc.enabled) return;
  const int n2 = n >> 1;
  const int stride = pc.stride;
  unsigned int* buf = (unsigned int*)bufp;
  volatile unsigned int* my_stage = (volatile unsigned int*)pc.my_stage;
  volatile unsigned int* peer_stage = (volatile unsigned int*)pc.peer_stage;
  volatile int* my_epoch = (volatile int*)(my_stage + 2 * stride);
  volatile int* my_flags = (volatile int*)(my_stage + 2 * stride + 1);
  volatile int* peer_flags = (volatile int*)(peer_stage + 2 * stride + 1);
  __shared__ int s_g;
  if (tid == 0) s_g = *my_epoch + 1;
  __syncthreads();
  const int g = s_g;
  const int slot = g & 1;
  volatile unsigned int* own = my_stage + slot * stride;
  volatile unsigned int* peer = peer_stage + slot * stride;
  // coalesced copy: first ceil(n2/NTHR) CTAs (e.g. 12 CTAs x 1KB for M=3), each
  // CTA covers NTHR contiguous words with all lanes active.
  const int active_cta = (n2 + q4hcse::NTHR - 1) / q4hcse::NTHR;
  if (cta < active_cta) {
    const int i = cta * q4hcse::NTHR + tid;
    if (i < n2) own[i] = buf[i];
  }
  __threadfence_system();
  q4rt::grid_barrier_auto(sc, sr, cta, q4hcse::NCTA);
  if (cta == 0 && tid == 0) {
    *my_epoch = g;
    my_flags[slot] = g;
    __threadfence_system();          // flush flag store to peer GPU
    while (peer_flags[slot] < g) {}
    __threadfence_system();          // acquire peer stage data
  }
  q4rt::grid_barrier_auto(sc, sr, cta, q4hcse::NCTA);
  if (cta < active_cta) {
    const int i = cta * q4hcse::NTHR + tid;
    if (i < n2) {
      unsigned a = buf[i], b = peer[i];
      buf[i] = add2bf_dev(a, b);
    }
  }
  q4rt::grid_barrier_auto(sc, sr, cta, q4hcse::NCTA);
}

__global__ __launch_bounds__(q4hcse::NTHR, 3)
void target_hc_gdn_kernel_ipc(SplitLayerParams p, PeerCommIPC pc) {
  const int cta = blockIdx.x, tid = threadIdx.x;
  q4hcse::hc_seg_body(p.hc_attn, cta, tid);
  q4rt::grid_barrier_auto(p.hc_attn.sync_cnt, p.hc_attn.sync_rel, cta, q4hcse::NCTA);
  if (p.gdn.state_bf16) q4mono::gdn_body_dispatch<q4mono::bf16>(p.gdn);
  else q4mono::gdn_body_dispatch<float>(p.gdn);
  q4rt::grid_barrier_auto(p.gdn.sync_cnt, p.gdn.sync_rel, cta, q4mono::NCTA);
  peer_allreduce_ipc((unsigned short*)p.gdn.out_partial, pc, p.M * 2048, cta, tid,
                     p.gdn.sync_cnt, p.gdn.sync_rel);
}

__global__ __launch_bounds__(q4hcse::NTHR, 3)
void target_hc_moe_kernel_ipc(SplitLayerParams p, PeerCommIPC pc, int pre_ar) {
  const int cta = blockIdx.x, tid = threadIdx.x;
  if (pre_ar) {
    peer_allreduce_ipc((unsigned short*)p.hc_mlp.prev_block, pc, p.M * 2048, cta, tid,
                       p.hc_mlp.sync_cnt, p.hc_mlp.sync_rel);
  }
  q4hcse::hc_seg_body(p.hc_mlp, cta, tid);
  q4rt::grid_barrier_auto(p.hc_mlp.sync_cnt, p.hc_mlp.sync_rel, cta, q4hcse::NCTA);
  q4ms2::moe_seg2_body(p.moe);
  q4rt::grid_barrier_auto(p.moe.sync_cnt, p.moe.sync_rel, cta, q4ms2::NCTA);
  peer_allreduce_ipc((unsigned short*)p.moe.out_partial, pc, p.M * 2048, cta, tid,
                     p.moe.sync_cnt, p.moe.sync_rel);
}

__global__ __launch_bounds__(q4hcse::NTHR, 3)
void target_hc_kernel(q4hcse::Params p) {
  q4hcse::hc_seg_body(p, blockIdx.x, threadIdx.x);
}

// GDN full mixer half: HC(attn) -> GDN local partial -> in-kernel TP2 allreduce(attn_out).
__global__ __launch_bounds__(q4hcse::NTHR, 3)
void target_hc_gdn_kernel(SplitLayerParams p, PeerComm pc) {
  const int cta = blockIdx.x, tid = threadIdx.x;
  q4hcse::hc_seg_body(p.hc_attn, cta, tid);
  q4rt::grid_barrier_auto(p.hc_attn.sync_cnt, p.hc_attn.sync_rel, cta, q4hcse::NCTA);
  if (p.gdn.state_bf16) q4mono::gdn_body_dispatch<q4mono::bf16>(p.gdn);
  else q4mono::gdn_body_dispatch<float>(p.gdn);
  q4rt::grid_barrier_auto(p.gdn.sync_cnt, p.gdn.sync_rel, cta, q4mono::NCTA);
  peer_allreduce_dev((unsigned short*)p.gdn.out_partial, pc, p.M * 2048, cta, tid,
                     p.gdn.sync_cnt, p.gdn.sync_rel);
}

// MLP half: optional in-kernel allreduce(attn_full) [QSA path] -> HC(mlp) -> MoE
// -> in-kernel allreduce(mlp_out). pre_ar=0 for GDN path because mixer already reduced attn.
__global__ __launch_bounds__(q4hcse::NTHR, 3)
void target_hc_moe_kernel(SplitLayerParams p, PeerComm pc, int pre_ar) {
  const int cta = blockIdx.x, tid = threadIdx.x;
  if (pre_ar) {
    peer_allreduce_dev((unsigned short*)p.hc_mlp.prev_block, pc, p.M * 2048, cta, tid,
                       p.hc_mlp.sync_cnt, p.hc_mlp.sync_rel);
  }
  q4hcse::hc_seg_body(p.hc_mlp, cta, tid);
  q4rt::grid_barrier_auto(p.hc_mlp.sync_cnt, p.hc_mlp.sync_rel, cta, q4hcse::NCTA);
  q4ms2::moe_seg2_body(p.moe);
  q4rt::grid_barrier_auto(p.moe.sync_cnt, p.moe.sync_rel, cta, q4ms2::NCTA);
  peer_allreduce_dev((unsigned short*)p.moe.out_partial, pc, p.M * 2048, cta, tid,
                     p.moe.sync_cnt, p.moe.sync_rel);
}

extern "C" int q4_target_hc_launch(const void* ps, void* stream) {
  q4hcse::Params p = *reinterpret_cast<const q4hcse::Params*>(ps);
  if (p.M < 1 || p.M > 4) return -4;
  target_hc_kernel<<<q4hcse::NCTA, q4hcse::NTHR, 0, (hipStream_t)stream>>>(p);
  return (int)hipGetLastError();
}
extern "C" int q4_target_hc_gdn_launch(const void* ps, const void* pcs, void* stream) {
  SplitLayerParams p = *reinterpret_cast<const SplitLayerParams*>(ps);
  PeerComm pc = *reinterpret_cast<const PeerComm*>(pcs);
  if (p.M < 1 || p.M > 4 || !pc.enabled) return -4;
  target_hc_gdn_kernel<<<q4hcse::NCTA, q4hcse::NTHR, 0, (hipStream_t)stream>>>(p, pc);
  return (int)hipGetLastError();
}
extern "C" int q4_target_hc_moe_launch(const void* ps, const void* pcs, int pre_ar, void* stream) {
  SplitLayerParams p = *reinterpret_cast<const SplitLayerParams*>(ps);
  PeerComm pc = *reinterpret_cast<const PeerComm*>(pcs);
  if (p.M < 1 || p.M > 4 || !pc.enabled) return -4;
  target_hc_moe_kernel<<<q4hcse::NCTA, q4hcse::NTHR, 0, (hipStream_t)stream>>>(p, pc, pre_ar);
  return (int)hipGetLastError();
}

extern "C" int q4_target_hc_gdn_launch_ipc(const void* ps, const void* pcs, void* stream) {
  SplitLayerParams p = *reinterpret_cast<const SplitLayerParams*>(ps);
  PeerCommIPC pc = *reinterpret_cast<const PeerCommIPC*>(pcs);
  if (p.M < 1 || p.M > 4 || !pc.enabled || pc.stride < p.M * 1024) return -4;
  target_hc_gdn_kernel_ipc<<<q4hcse::NCTA, q4hcse::NTHR, 0, (hipStream_t)stream>>>(p, pc);
  return (int)hipGetLastError();
}
extern "C" int q4_target_hc_moe_launch_ipc(const void* ps, const void* pcs, int pre_ar, void* stream) {
  SplitLayerParams p = *reinterpret_cast<const SplitLayerParams*>(ps);
  PeerCommIPC pc = *reinterpret_cast<const PeerCommIPC*>(pcs);
  if (p.M < 1 || p.M > 4 || !pc.enabled || pc.stride < p.M * 1024) return -4;
  target_hc_moe_kernel_ipc<<<q4hcse::NCTA, q4hcse::NTHR, 0, (hipStream_t)stream>>>(p, pc, pre_ar);
  return (int)hipGetLastError();
}

// Standalone 1-CTA peer allreduce: host-pinned flags (proven visibility) + peer-mapped
// GPU staging data (fast path). Graph replay safe: epoch lives in host-visible flags and
// advances inside the kernel each replay.
__global__ __launch_bounds__(256, 1)
void ipc_ar_kernel(unsigned short* bufp, PeerComm pc, unsigned int* my_stage,
                   unsigned int* peer_stage, int n, int stride) {
  const int tid = threadIdx.x;
  const int n2 = n >> 1;
  unsigned int* buf = (unsigned int*)bufp;
  volatile int* myepoch = (volatile int*)(pc.hflags + pc.rank * 64 + 60);
  __shared__ int s_g;
  if (tid == 0) s_g = *myepoch + 1;
  __syncthreads();
  const int g = s_g;
  const int slot = g & 1;
  unsigned int* own = my_stage + slot * stride;
  volatile unsigned int* peer = (volatile unsigned int*)(peer_stage + slot * stride);
  for (int i = tid; i < n2; i += 256) own[i] = buf[i];
  __threadfence_system();
  __syncthreads();
  volatile int* myflag = (volatile int*)(pc.hflags + pc.rank * 64 + slot * 32);
  volatile int* peerflag = (volatile int*)(pc.hflags + (1 - pc.rank) * 64 + slot * 32);
  if (tid == 0) {
    *myepoch = g;
    *myflag = g;
    __threadfence_system();
    while (*peerflag < g) {}
    __threadfence_system();
  }
  __syncthreads();
  for (int i = tid; i < n2; i += 256) {
    unsigned a = buf[i], b = peer[i];
    buf[i] = add2bf_dev(a, b);
  }
}

extern "C" int q4_target_ipc_ar_launch(void* bufp, int n, const void* pcs,
                                       const void* my_stage, const void* peer_stage,
                                       int stride, void* stream) {
  PeerComm pc = *reinterpret_cast<const PeerComm*>(pcs);
  if (!pc.enabled || n <= 0 || n > stride * 2 || (n & 1)) return -4;
  ipc_ar_kernel<<<1, 256, 0, (hipStream_t)stream>>>(
      (unsigned short*)bufp, pc, (unsigned int*)my_stage,
      (unsigned int*)peer_stage, n, stride);
  return (int)hipGetLastError();
}

// Standalone 1-CTA allreduce over shared host-pinned staging (existing PeerComm.hdata).
// Coalesced 256-thread copy into one contiguous 1KB-per-warp block: avoids the 240-CTA
// scattered PCIe writes of peer_allreduce_dev; graph safe via host-pinned device epoch.
__global__ __launch_bounds__(1024, 1)
void host_ar_kernel(unsigned short* bufp, PeerComm pc, int n) {
  const int tid = threadIdx.x;
  const int nthr = blockDim.x;
  const int n2 = n >> 1;
  unsigned int* buf = (unsigned int*)bufp;
  volatile int* myepoch = (volatile int*)(pc.hflags + pc.rank * 64 + 60);
  __shared__ int s_g;
  if (tid == 0) s_g = *myepoch + 1;
  __syncthreads();
  const int g = s_g;
  const int slot = g & 1;
  volatile unsigned int* own = (volatile unsigned int*)(pc.hdata + (size_t)(slot * 2 + pc.rank) * 4096);
  volatile unsigned int* peer = (volatile unsigned int*)(pc.hdata + (size_t)(slot * 2 + (1 - pc.rank)) * 4096);
  for (int i = tid; i < n2; i += nthr) own[i] = buf[i];
  __threadfence_system();
  __syncthreads();
  volatile int* myflag = (volatile int*)(pc.hflags + pc.rank * 64 + slot * 32);
  volatile int* peerflag = (volatile int*)(pc.hflags + (1 - pc.rank) * 64 + slot * 32);
  if (tid == 0) {
    *myepoch = g;
    *myflag = g;
    __threadfence_system();
    while (*peerflag < g) {}
    __threadfence_system();
  }
  __syncthreads();
  for (int i = tid; i < n2; i += nthr) {
    unsigned a = buf[i], b = peer[i];
    buf[i] = add2bf_dev(a, b);
  }
}

__global__ __launch_bounds__(1024, 1)
void host_ar_vec_kernel(unsigned short* bufp, PeerComm pc, int n) {
  const int tid = threadIdx.x;
  const int nthr = blockDim.x;
  const int n2 = n >> 1;
  const int n4 = n2 >> 2;
  unsigned int* buf = (unsigned int*)bufp;
  unsigned int* buf4 = buf;
  volatile int* myepoch = (volatile int*)(pc.hflags + pc.rank * 64 + 60);
  __shared__ int s_g;
  if (tid == 0) s_g = *myepoch + 1;
  __syncthreads();
  const int g = s_g;
  const int slot = g & 1;
  unsigned int* own = (unsigned int*)(pc.hdata + (size_t)(slot * 2 + pc.rank) * 4096);
  volatile unsigned int* peer = (volatile unsigned int*)(pc.hdata + (size_t)(slot * 2 + (1 - pc.rank)) * 4096);
  uint4* own4 = (uint4*)own;
  const uint4* b4 = (const uint4*)buf4;
  for (int i = tid; i < n4; i += nthr) own4[i] = b4[i];
  __threadfence_system();
  __syncthreads();
  volatile int* myflag = (volatile int*)(pc.hflags + pc.rank * 64 + slot * 32);
  volatile int* peerflag = (volatile int*)(pc.hflags + (1 - pc.rank) * 64 + slot * 32);
  if (tid == 0) {
    *myepoch = g;
    *myflag = g;
    __threadfence_system();
    while (*peerflag < g) {}
    __threadfence_system();
  }
  __syncthreads();
  uint4* out4 = (uint4*)buf4;
  for (int i = tid; i < n4; i += nthr) {
    uint4 a = b4[i];
    uint4 b;
    b.x = peer[i*4+0]; b.y = peer[i*4+1]; b.z = peer[i*4+2]; b.w = peer[i*4+3];
    uint4 r;
    r.x = add2bf_dev(a.x, b.x); r.y = add2bf_dev(a.y, b.y);
    r.z = add2bf_dev(a.z, b.z); r.w = add2bf_dev(a.w, b.w);
    out4[i] = r;
  }
}

extern "C" int q4_target_host_ar_nt_launch(void* bufp, int n, const void* pcs, int nt, void* stream) {
  PeerComm pc = *reinterpret_cast<const PeerComm*>(pcs);
  if (!pc.enabled || n <= 0 || n > 8192 || (n & 1) || nt < 1 || nt > 1024 || (nt & 31)) return -4;
  host_ar_kernel<<<1, nt, 0, (hipStream_t)stream>>>((unsigned short*)bufp, pc, n);
  return (int)hipGetLastError();
}
extern "C" int q4_target_host_ar_vec_launch(void* bufp, int n, const void* pcs, int nt, void* stream) {
  PeerComm pc = *reinterpret_cast<const PeerComm*>(pcs);
  if (!pc.enabled || n <= 0 || n > 8192 || (n & 1) || (n & 7) || nt < 1 || nt > 1024 || (nt & 31)) return -4;
  host_ar_vec_kernel<<<1, nt, 0, (hipStream_t)stream>>>((unsigned short*)bufp, pc, n);
  return (int)hipGetLastError();
}
extern "C" int q4_target_host_ar_launch(void* bufp, int n, const void* pcs, void* stream) {
  PeerComm pc = *reinterpret_cast<const PeerComm*>(pcs);
  if (!pc.enabled || n <= 0 || n > 8192 || (n & 1)) return -4;
  host_ar_kernel<<<1, 256, 0, (hipStream_t)stream>>>((unsigned short*)bufp, pc, n);
  return (int)hipGetLastError();
}

// Two-kernel graph-safe P2P allreduce: put kernel (copy to own GPU staging + publish),
// then add kernel (wait peer flag + read peer-mapped staging). Splitting across kernel
// boundaries guarantees the writer's L2 writes are flushed before the peer add observes
// the flag, avoiding the in-kernel cross-GPU L2 visibility issue seen with IPC loads.
__global__ __launch_bounds__(256, 1)
void ipc_ar_put_kernel(unsigned short* bufp, PeerComm pc, unsigned int* my_stage,
                       int n, int stride) {
  const int tid = threadIdx.x;
  const int n2 = n >> 1;
  unsigned int* buf = (unsigned int*)bufp;
  volatile int* myepoch = (volatile int*)(pc.hflags + pc.rank * 64 + 60);
  __shared__ int s_g;
  if (tid == 0) s_g = *myepoch + 1;
  __syncthreads();
  const int g = s_g;
  const int slot = g & 1;
  unsigned int* own = my_stage + slot * stride;
  for (int i = tid; i < n2; i += 256) own[i] = buf[i];
  __threadfence_system();
  __syncthreads();
  volatile int* myflag = (volatile int*)(pc.hflags + pc.rank * 64 + slot * 32);
  if (tid == 0) {
    *myepoch = g;
    *myflag = g;
    __threadfence_system();
  }
}

__global__ __launch_bounds__(256, 1)
void ipc_ar_add_kernel(unsigned short* bufp, PeerComm pc, unsigned int* peer_stage,
                       int n, int stride) {
  const int tid = threadIdx.x;
  const int n2 = n >> 1;
  unsigned int* buf = (unsigned int*)bufp;
  volatile int* myepoch = (volatile int*)(pc.hflags + pc.rank * 64 + 60);
  __shared__ int s_g;
  if (tid == 0) s_g = *myepoch;
  __syncthreads();
  const int g = s_g;
  const int slot = g & 1;
  volatile unsigned int* peer = (volatile unsigned int*)(peer_stage + slot * stride);
  volatile int* peerflag = (volatile int*)(pc.hflags + (1 - pc.rank) * 64 + slot * 32);
  if (tid == 0) {
    while (*peerflag < g) {}
    __threadfence_system();
  }
  __syncthreads();
  for (int i = tid; i < n2; i += 256) {
    unsigned a = buf[i], b = peer[i];
    buf[i] = add2bf_dev(a, b);
  }
}

extern "C" int q4_target_ipc_ar2_launch(void* bufp, int n, const void* pcs,
                                        const void* my_stage, const void* peer_stage,
                                        int stride, void* stream) {
  PeerComm pc = *reinterpret_cast<const PeerComm*>(pcs);
  if (!pc.enabled || n <= 0 || n > stride * 2 || (n & 1)) return -4;
  hipStream_t st = (hipStream_t)stream;
  ipc_ar_put_kernel<<<1, 256, 0, st>>>((unsigned short*)bufp, pc,
      (unsigned int*)my_stage, n, stride);
  int rc = (int)hipGetLastError();
  if (rc != 0) return rc;
  ipc_ar_add_kernel<<<1, 256, 0, st>>>((unsigned short*)bufp, pc,
      (unsigned int*)peer_stage, n, stride);
  return (int)hipGetLastError();
}

// Three-kernel P2P allreduce with explicit kernel-boundary flush:
//   put(copy local->own staging) -> setflag(epoch+flag) -> add(wait peer flag, read peer staging)
// Kernel completion flushes writer L2 before the flag publish kernel runs, so peer add
// reads coherent data regardless of in-kernel fence semantics.
__global__ __launch_bounds__(256, 1)
void ipc_ar3_put_kernel(unsigned short* bufp, PeerComm pc, unsigned int* my_stage,
                        int n, int stride) {
  const int tid = threadIdx.x;
  const int n2 = n >> 1;
  unsigned int* buf = (unsigned int*)bufp;
  volatile int* myepoch = (volatile int*)(my_stage + 2 * stride);
  __shared__ int s_g;
  if (tid == 0) s_g = *myepoch + 1;
  __syncthreads();
  const int slot = s_g & 1;
  unsigned int* own = my_stage + slot * stride;
  for (int i = tid; i < n2; i += 256) own[i] = buf[i];
  __threadfence_system();
  __syncthreads();
}

__global__ __launch_bounds__(32, 1)
void ipc_ar3_flag_kernel(PeerComm pc, unsigned int* my_stage, int stride) {
  if (threadIdx.x != 0) return;
  volatile int* myepoch = (volatile int*)(my_stage + 2 * stride);
  const int g = *myepoch + 1;
  const int slot = g & 1;
  volatile int* myflag = (volatile int*)(pc.hflags + pc.rank * 64 + slot * 32);
  *myepoch = g;
  *myflag = g;
  __threadfence_system();
}

__global__ __launch_bounds__(256, 1)
void ipc_ar3_add_kernel(unsigned short* bufp, PeerComm pc, unsigned int* my_stage,
                        unsigned int* peer_stage, int n, int stride) {
  const int tid = threadIdx.x;
  const int n2 = n >> 1;
  unsigned int* buf = (unsigned int*)bufp;
  volatile int* myepoch = (volatile int*)(my_stage + 2 * stride);
  __shared__ int s_g;
  if (tid == 0) s_g = *myepoch;
  __syncthreads();
  const int g = s_g;
  const int slot = g & 1;
  volatile unsigned int* peer = (volatile unsigned int*)(peer_stage + slot * stride);
  volatile int* peerflag = (volatile int*)(pc.hflags + (1 - pc.rank) * 64 + slot * 32);
  if (tid == 0) {
    while (*peerflag < g) {}
    __threadfence_system();
  }
  __syncthreads();
  for (int i = tid; i < n2; i += 256) {
    unsigned a = buf[i];
    unsigned b = __atomic_load_n((unsigned int*)&peer[i], __ATOMIC_ACQUIRE);
    buf[i] = add2bf_dev(a, b);
  }
  __syncthreads();
  if (tid == 0) {
    volatile unsigned int* dbg = my_stage + 2 * stride + 4;
    dbg[0] = (unsigned)g; dbg[1] = (unsigned)slot;
    dbg[2] = peer[0]; dbg[3] = buf[0];
  }
}

extern "C" int q4_target_ipc_ar3_launch(void* bufp, int n, const void* pcs,
                                        const void* my_stage, const void* peer_stage,
                                        int stride, void* stream) {
  PeerComm pc = *reinterpret_cast<const PeerComm*>(pcs);
  if (!pc.enabled || n <= 0 || n > stride * 2 || (n & 1)) return -4;
  hipStream_t st = (hipStream_t)stream;
  ipc_ar3_put_kernel<<<1, 256, 0, st>>>((unsigned short*)bufp, pc,
      (unsigned int*)my_stage, n, stride);
  ipc_ar3_flag_kernel<<<1, 32, 0, st>>>(pc, (unsigned int*)my_stage, stride);
  ipc_ar3_add_kernel<<<1, 256, 0, st>>>((unsigned short*)bufp, pc,
      (unsigned int*)my_stage, (unsigned int*)peer_stage, n, stride);
  return (int)hipGetLastError();
}
