// mono_runtime.cuh — Qwen4 gfx936 Monokernel V1 通用设备侧 Persistent Runtime
// 供 HC / GDN / MoE / QSA 计算段共用：epoch barrier、CTA/warp 角色划分、
// tagged mailbox、权重预取、LDS 双缓冲槽与槽位级生产者消费者协议。
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace q4rt {

// ---- CTA / warp 专业化角色 ----
template<int NTHR>
struct WarpRoles {
  static constexpr int NWARP = NTHR / 32;
  int w, lane, cta, tid;
  __device__ __forceinline__ WarpRoles() {
    cta = blockIdx.x; tid = threadIdx.x; w = tid >> 5; lane = tid & 31;
  }
  __device__ __forceinline__ int gwarp(int warps_per_cta) const { return cta * warps_per_cta + w; }
  __device__ __forceinline__ bool is_role(int idx, int stride) const { return (w % stride) == idx; }
};

// ---- 全网格 arrival-counter epoch barrier ----
// 每轮 round 单调递增；NCTA 必须 <= 实际可同时常驻 CTA 数。
__device__ __forceinline__ void grid_barrier(int* cnt, int* rel, int cta, int round, int ncta) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    int old = atomicAdd(cnt, 1);
    if (old == round * ncta - 1) {
      __threadfence();
      atomicExch(rel, round);
    } else {
      while (atomicAdd(rel, 0) < round) {}
      __threadfence();
    }
  }
  __syncthreads();
}


// ---- 可 Graph Replay 的全网格 barrier：不需要 host 递增 round ----
// 返回当前全局 generation（每次 barrier 唯一递增），可作 mailbox tag。
// 计数器在最后一个 CTA 到达时原子复位，因此 CUDA Graph 重复 replay 安全。
__device__ __forceinline__ int grid_barrier_auto(int* cnt, int* rel, int cta, int ncta) {
  __shared__ int sgen;
  __syncthreads();
  if (threadIdx.x == 0) {
    int gen = atomicAdd(rel, 0);
    __threadfence();
    int old = atomicAdd(cnt, 1);
    if (old == ncta - 1) {
      atomicExch(cnt, 0);
      __threadfence();
      atomicExch(rel, gen + 1);
    } else {
      while (atomicAdd(rel, 0) == gen) {}
      __threadfence();
    }
    sgen = gen + 1;
  }
  __syncthreads();
  return sgen;
}

// ---- token 级 tagged mailbox (双槽, 单调 tag 协议) ----
// slot 内数据由生产者写完并 threadfence 后发布 tag；消费者等待 tag 匹配。
// 数据区和 tag 分离，便于不同计算段复用同一环形槽。
template<int NSLOT>
struct Mailbox {
  volatile int tag[NSLOT];
  int pad[NSLOT]; // 避免 tag 与数据伪共享
  __device__ __forceinline__ void init_slot(int s) { tag[s] = 0; }
  __device__ __forceinline__ void publish(int s, int t) {
    __threadfence();
    atomicExch((int*)&tag[s], t);
  }
  __device__ __forceinline__ void wait(int s, int t) const {
    while (atomicAdd((int*)&tag[s], 0) < t) {}
    __threadfence();
  }
};

// ---- 权重/激活 uint4 预取 ----
__device__ __forceinline__ void prefetch_l2(const void* ptr, int bytes = 128) {
  const char* p = (const char*)ptr;
  for (int i = 0; i < bytes; i += 64) __builtin_prefetch(p + i, 0, 1);
}
__device__ __forceinline__ void prefetch_lds(const void* smem_ptr) {
  (void)smem_ptr; // LDS 无需显式指令；保留接口供预取策略切换
}

// ---- LDS 双缓冲槽：生产方写入, 消费方读取 ----
template<int BYTES>
struct LdsDoubleBuffer {
  alignas(16) uint8_t buf[2][BYTES];
  __device__ __forceinline__ uint8_t* slot(int i) { return buf[i & 1]; }
  __device__ __forceinline__ const uint8_t* slot(int i) const { return buf[i & 1]; }
};

// ---- CTA 内 warp 组生产者/消费者局部同步 ----
// producer_warps 负责搬入 slot, consumer_warps 负责计算；用 shared flag 通知。
template<int NPROD, int NCONS>
struct WarpPipeline {
  volatile int full;
  volatile int empty;
  __device__ __forceinline__ void init() { if (threadIdx.x == 0) { full = 0; empty = 0; } __syncthreads(); }
  __device__ __forceinline__ void producer_ready(int round) {
    __syncthreads();
    if (threadIdx.x == 0) { __threadfence_block(); atomicExch((int*)&full, round); }
  }
  __device__ __forceinline__ void consumer_wait(int round) const {
    while (*(volatile int*)&full < round) {}
    __threadfence_block();
  }
  __device__ __forceinline__ void consumer_done(int round) {
    __syncthreads();
    if (threadIdx.x == 0) { __threadfence_block(); atomicExch((int*)&empty, round); }
  }
  __device__ __forceinline__ void producer_wait(int round) const {
    while (*(volatile int*)&empty < round) {}
    __threadfence_block();
  }
};

} // namespace q4rt
