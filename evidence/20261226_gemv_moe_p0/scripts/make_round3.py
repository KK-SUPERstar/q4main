#!/usr/bin/env python3
"""Generate Round-3 GEMV candidates (gemv_opt_r3.hip) from build_src/gemv_opt.hip.

Bit-exact invariants (same as round 1/2, proven bitwise-equal on M=1..4):
- unchanged plan_split / real_split / kper_for (split count and K slice boundaries)
- unchanged per-lane K subset: lane L accumulates uint4 indices i = L, L+32, L+64, ...
  in strictly increasing i order into acc[m][0]/acc[m][1] (even/odd bf16 halves)
- unchanged pairwise acc0+acc1 and __shfl_down(16,8,4,2,1) tree
- unchanged CG Phase-2 summation zz=0..rs-1 from 0.f
Only memory path (LDS staging of A shared by all 8 warps in CTA) and CTA scheduling
(grid-stride persistent CTAs / multi-column per warp) change.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
src = (ROOT / "build_src/gemv_opt.hip").read_text()
start = src.index("inline int run_opt(")
end = src.index("}  // namespace q4gemvopt")
prefix = src[:start]

new_code = r'''// ---------------- Round 3: LDS-staged A + persistent wave-aligned CTAs ----------------
// Each CTA (256 threads = 8 wave32 warps) cooperatively loads the A slice chunk
// into LDS once per K-chunk; all 8 warps read A from LDS while streaming W uint4
// from global. For lane L the global/LDS uint4 index sequence is
// i = vb + u*32 + L (u ascending, vb ascending by UB*32) == L, L+32, L+64, ... .
template <int MCAP, int CW, int UB>
__global__ void __launch_bounds__(256) gemv_opt_mk_lds(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W,
    uint16_t* __restrict__ C, int M, int K, int N) {
  constexpr int IW = UB * 32;  // uint4 indices per lane-chunk across warp
  __shared__ uint4 sa[MCAP][IW + 4];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  constexpr int GROUP = 8 * CW;
  const int groups_total = (N + GROUP - 1) / GROUP;
  const int vecN = K >> 3;
  const int tail0 = vecN << 3;
  const int rem = K - tail0;

  for (int g = blockIdx.x; g < groups_total; g += gridDim.x) {
    const int nb = g * GROUP + warp * CW;
    float acc[CW][MCAP][2];
#pragma unroll
    for (int c = 0; c < CW; ++c)
#pragma unroll
      for (int m = 0; m < MCAP; ++m) { acc[c][m][0] = 0.f; acc[c][m][1] = 0.f; }

    for (int vb = 0; vb < vecN; vb += IW) {
      const int cnt = (vecN - vb < IW) ? (vecN - vb) : IW;
#pragma unroll
      for (int m = 0; m < MCAP; ++m) {
        if (m < M) {
          for (int j = threadIdx.x; j < cnt; j += 256) {
            sa[m][j] = *reinterpret_cast<const uint4*>(A + (size_t)m * K + ((vb + j) << 3));
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int u = 0; u < UB; ++u) {
        const int i = vb + u * 32 + lane;
        if (i < vb + cnt) {
          const int kk = i << 3;
          V8 wv[CW], av;
#pragma unroll
          for (int c = 0; c < CW; ++c) {
            if (nb + c < N) wv[c].v = *reinterpret_cast<const uint4*>(W + (size_t)(nb + c) * K + kk);
          }
#pragma unroll
          for (int m = 0; m < MCAP; ++m) {
            if (m < M) {
              av.v = sa[m][u * 32 + lane];
#pragma unroll
              for (int c = 0; c < CW; ++c) {
                if (nb + c < N) fma_vec<MCAP>(wv[c], av, acc[c][m][0], acc[c][m][1]);
              }
            }
          }
        }
      }
      __syncthreads();
    }
    for (int i = lane; i < rem; i += 32) {
      const int kk = tail0 + i;
#pragma unroll
      for (int c = 0; c < CW; ++c) {
        if (nb + c < N) {
          const float wf = to_f(W[(size_t)(nb + c) * K + kk]);
#pragma unroll
          for (int m = 0; m < MCAP; ++m) acc[c][m][0] = fmaf(to_f(A[(size_t)m * K + kk]), wf, acc[c][m][0]);
        }
      }
    }
#pragma unroll
    for (int c = 0; c < CW; ++c) {
      const int n = nb + c;
      if (n < N) {
#pragma unroll
        for (int m = 0; m < MCAP; ++m) {
          if (m < M) {
            float v = acc[c][m][0] + acc[c][m][1];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
            if (lane == 0) C[(size_t)m * N + n] = from_f(v);
          }
        }
      }
    }
  }
}

template <int MCAP, int RS>
__global__ void __launch_bounds__(256) gemv_opt_cg_lds(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W,
    float* __restrict__ P, uint16_t* __restrict__ C,
    unsigned int* __restrict__ counters, int M, int K, int N, int kper) {
  constexpr int IW = 128;  // UB=4
  __shared__ uint4 sa[MCAP][IW + 4];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 8 + warp;
  const int z = blockIdx.z;
  const int k0 = z * kper;
  const bool cta_active = (((int)blockIdx.x * 8) < N) && (k0 < K);
  float acc[MCAP][2];
#pragma unroll
  for (int m = 0; m < MCAP; ++m) { acc[m][0] = 0.f; acc[m][1] = 0.f; }
  if (cta_active) {
    const int k1 = (k0 + kper < K) ? (k0 + kper) : K;
    const uint16_t* __restrict__ w = W + (size_t)(n < N ? n : N - 1) * K;
    const int count = k1 - k0;
    const int vecN = count >> 3;
    const int tail0 = k0 + (vecN << 3);
    const int rem = count - (vecN << 3);
    for (int vb = 0; vb < vecN; vb += IW) {
      const int cnt = (vecN - vb < IW) ? (vecN - vb) : IW;
#pragma unroll
      for (int m = 0; m < MCAP; ++m) {
        if (m < M) {
          for (int j = threadIdx.x; j < cnt; j += 256) {
            sa[m][j] = *reinterpret_cast<const uint4*>(A + (size_t)m * K + k0 + ((vb + j) << 3));
          }
        }
      }
      __syncthreads();
      if (n < N) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int i = vb + u * 32 + lane;
          if (i < vb + cnt) {
            const int kk = k0 + (i << 3);
            V8 wv, av;
            wv.v = *reinterpret_cast<const uint4*>(w + kk);
#pragma unroll
            for (int m = 0; m < MCAP; ++m) {
              if (m < M) {
                av.v = sa[m][u * 32 + lane];
                fma_vec<MCAP>(wv, av, acc[m][0], acc[m][1]);
              }
            }
          }
        }
      }
      __syncthreads();
    }
    if (n < N) {
      for (int i = lane; i < rem; i += 32) {
        const int kk = tail0 + i;
        const float wf = to_f(w[kk]);
#pragma unroll
        for (int m = 0; m < MCAP; ++m) acc[m][0] = fmaf(to_f(A[(size_t)m * K + kk]), wf, acc[m][0]);
      }
#pragma unroll
      for (int m = 0; m < MCAP; ++m) {
        if (m < M) {
          float v = acc[m][0] + acc[m][1];
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
          if (lane == 0) P[((size_t)z * M + m) * N + n] = v;
        }
      }
    }
  }
  __threadfence();
  __syncthreads();
  __shared__ bool isLast;
  if (threadIdx.x == 0) {
    unsigned int t = atomicAdd(counters + blockIdx.x, 1u);
    isLast = (t == (unsigned int)(RS - 1));
  }
  __syncthreads();
  if (isLast) {
    const int n0 = blockIdx.x * 8;
    const int cols = (N - n0 < 8) ? (N - n0) : 8;
    const int total = cols * M;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
      const int c = idx % cols;
      const int m = idx / cols;
      const int nn = n0 + c;
      float pv[RS];
#pragma unroll
      for (int zz = 0; zz < RS; ++zz) pv[zz] = P[((size_t)zz * M + m) * N + nn];
      float acc = 0.f;
#pragma unroll
      for (int zz = 0; zz < RS; ++zz) acc += pv[zz];
      C[(size_t)m * N + nn] = from_f(acc);
    }
    if (threadIdx.x == 0) counters[blockIdx.x] = 0u;
  }
}

template <int MCAP, int CW, int UB>
inline void launch_mk_lds(const uint16_t* A, const uint16_t* W, uint16_t* C,
                          int M, int K, int N, int cap, hipStream_t st) {
  constexpr int GROUP = 8 * CW;
  const int groups = (N + GROUP - 1) / GROUP;
  const int g = groups < cap ? groups : cap;
  dim3 grid((unsigned)g, 1, 1);
  hipLaunchKernelGGL((gemv_opt_mk_lds<MCAP, CW, UB>), grid, dim3(256), 0, st, A, W, C, M, K, N);
}

template <int MCAP>
inline void launch_cg_lds_rs(const void* A, const void* W, float* P, void* C, unsigned int* counters,
                             int M, int K, int N, int kper, int rs, hipStream_t st) {
  dim3 grid((unsigned)((N + 7) / 8), 1, (unsigned)rs);
  if (rs == 8) hipLaunchKernelGGL((gemv_opt_cg_lds<MCAP, 8>), grid, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (float*)P, (uint16_t*)C, counters, M, K, N, kper);
  else if (rs == 4) hipLaunchKernelGGL((gemv_opt_cg_lds<MCAP, 4>), grid, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (float*)P, (uint16_t*)C, counters, M, K, N, kper);
  else if (rs == 2) hipLaunchKernelGGL((gemv_opt_cg_lds<MCAP, 2>), grid, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (float*)P, (uint16_t*)C, counters, M, K, N, kper);
}

inline int run_opt_r3_kernel(const void* A, const void* W, void* C, void* scratch,
                             unsigned int* counters, int M, int K, int N, hipStream_t st, int mode) {
  const int s = q4gemvsk::plan_split(K, N);
  const int rs = q4gemvsk::real_split(K, s);
  const int kper = q4gemvsk::kper_for(K, s);
  float* P = (float*)scratch;
  if (M < 1 || M > 4) return -1;

  if (rs == 1) {
    dim3 grid1((unsigned)((N + 7) / 8), 1, 1);
    dim3 grid2((unsigned)((N + 15) / 16), 1, 1);
    // modes 1..5 reuse Round-1/2 kernels (kept above run_opt in file)
    if (mode == 1 || mode == 2 || mode == 3) {
      if (mode == 1) {
        if (M == 1) hipLaunchKernelGGL((gemv_opt_mk<1,1,4>), grid1, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else if (M == 2) hipLaunchKernelGGL((gemv_opt_mk<2,1,4>), grid1, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else if (M == 3) hipLaunchKernelGGL((gemv_opt_mk<3,1,4>), grid1, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else hipLaunchKernelGGL((gemv_opt_mk<4,1,4>), grid1, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
      } else if (mode == 2) {
        if (M == 1) hipLaunchKernelGGL((gemv_opt_mk<1,2,4>), grid2, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else if (M == 2) hipLaunchKernelGGL((gemv_opt_mk<2,2,4>), grid2, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else if (M == 3) hipLaunchKernelGGL((gemv_opt_mk<3,2,4>), grid2, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else hipLaunchKernelGGL((gemv_opt_mk<4,2,4>), grid2, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
      } else {
        dim3 grid4((unsigned)((N + 31) / 32), 1, 1);
        if (M == 1) hipLaunchKernelGGL((gemv_opt_mk<1,4,4>), grid4, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else if (M == 2) hipLaunchKernelGGL((gemv_opt_mk<2,4,4>), grid4, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else if (M == 3) hipLaunchKernelGGL((gemv_opt_mk<3,4,4>), grid4, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else hipLaunchKernelGGL((gemv_opt_mk<4,4,4>), grid4, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
      }
      return (int)hipGetLastError();
    }
    if (mode == 4 || mode == 5) {
      mode = (K >= 1024 ? 2 : 1);
      if (mode == 2) {
        if (M == 1) hipLaunchKernelGGL((gemv_opt_mk<1,2,4>), grid2, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else if (M == 2) hipLaunchKernelGGL((gemv_opt_mk<2,2,4>), grid2, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else if (M == 3) hipLaunchKernelGGL((gemv_opt_mk<3,2,4>), grid2, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else hipLaunchKernelGGL((gemv_opt_mk<4,2,4>), grid2, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
      } else {
        if (M == 1) hipLaunchKernelGGL((gemv_opt_mk<1,1,4>), grid1, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else if (M == 2) hipLaunchKernelGGL((gemv_opt_mk<2,1,4>), grid1, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else if (M == 3) hipLaunchKernelGGL((gemv_opt_mk<3,1,4>), grid1, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
        else hipLaunchKernelGGL((gemv_opt_mk<4,1,4>), grid1, dim3(256), 0, st, (const uint16_t*)A, (const uint16_t*)W, (uint16_t*)C, M, K, N);
      }
      return (int)hipGetLastError();
    }
    // LDS persistent modes 6..10
    if (mode == 6 || mode == 7 || mode == 8 || mode == 9 || mode == 10) {
      if (mode == 6) {
        if (M == 1) launch_mk_lds<1,1,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else if (M == 2) launch_mk_lds<2,1,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else if (M == 3) launch_mk_lds<3,1,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else launch_mk_lds<4,1,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
      } else if (mode == 7) {
        if (M == 1) launch_mk_lds<1,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else if (M == 2) launch_mk_lds<2,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else if (M == 3) launch_mk_lds<3,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else launch_mk_lds<4,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
      } else if (mode == 8) {
        if (M == 1) launch_mk_lds<1,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,320,st);
        else if (M == 2) launch_mk_lds<2,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,320,st);
        else if (M == 3) launch_mk_lds<3,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,320,st);
        else launch_mk_lds<4,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,320,st);
      } else if (mode == 9) {
        if (M == 1) launch_mk_lds<1,4,2>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else if (M == 2) launch_mk_lds<2,4,2>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else if (M == 3) launch_mk_lds<3,4,2>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else launch_mk_lds<4,4,2>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
      } else {
        if (M == 1) launch_mk_lds<1,4,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else if (M == 2) launch_mk_lds<2,4,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else if (M == 3) launch_mk_lds<3,4,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
        else launch_mk_lds<4,4,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,160,st);
      }
      return (int)hipGetLastError();
    }
    // LDS non-persistent exact grid modes 11..13
    if (mode == 11 || mode == 12 || mode == 13) {
      const int cap = 1 << 30;
      if (mode == 11) {
        if (M == 1) launch_mk_lds<1,1,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
        else if (M == 2) launch_mk_lds<2,1,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
        else if (M == 3) launch_mk_lds<3,1,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
        else launch_mk_lds<4,1,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
      } else if (mode == 12) {
        if (M == 1) launch_mk_lds<1,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
        else if (M == 2) launch_mk_lds<2,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
        else if (M == 3) launch_mk_lds<3,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
        else launch_mk_lds<4,2,4>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
      } else {
        if (M == 1) launch_mk_lds<1,4,2>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
        else if (M == 2) launch_mk_lds<2,4,2>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
        else if (M == 3) launch_mk_lds<3,4,2>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
        else launch_mk_lds<4,4,2>((const uint16_t*)A,(const uint16_t*)W,(uint16_t*)C,M,K,N,cap,st);
      }
      return (int)hipGetLastError();
    }
    return -1;
  }

  // rs > 1 paths
  if (rs != 2 && rs != 4 && rs != 8) return -1;
  if (mode == 6 || mode == 7 || mode == 8 || mode == 9 || mode == 10 || mode == 11 || mode == 12 || mode == 13) {
    if (M == 1) launch_cg_lds_rs<1>(A, W, P, C, counters, M, K, N, kper, rs, st);
    else if (M == 2) launch_cg_lds_rs<2>(A, W, P, C, counters, M, K, N, kper, rs, st);
    else if (M == 3) launch_cg_lds_rs<3>(A, W, P, C, counters, M, K, N, kper, rs, st);
    else launch_cg_lds_rs<4>(A, W, P, C, counters, M, K, N, kper, rs, st);
    return (int)hipGetLastError();
  }
  // modes 1..5 all use cg_opt in round 1/2
  if (M == 1) launch_cg_rs<1>(A, W, P, C, counters, M, K, N, kper, rs, st);
  else if (M == 2) launch_cg_rs<2>(A, W, P, C, counters, M, K, N, kper, rs, st);
  else if (M == 3) launch_cg_rs<3>(A, W, P, C, counters, M, K, N, kper, rs, st);
  else launch_cg_rs<4>(A, W, P, C, counters, M, K, N, kper, rs, st);
  return (int)hipGetLastError();
}

struct OptTableEnt { int K, N, rs, mode; };
inline int lookup_table_mode(int K, int N, int rs) {
  static OptTableEnt ents[64];
  static int cnt = -1;
  if (cnt < 0) {
    cnt = 0;
    const char* s = getenv("Q4_GEMV_OPT_TABLE");
    if (s) {
      const char* p = s;
      while (*p && cnt < 64) {
        int k = 0, n = 0, r = 0, m = 0, adv = 0;
        if (sscanf(p, "%d,%d,%d:%d%n", &k, &n, &r, &m, &adv) == 4) {
          ents[cnt].K = k; ents[cnt].N = n; ents[cnt].rs = r; ents[cnt].mode = m;
          cnt++;
          p += adv;
          while (*p == ';' || *p == ',' || *p == ' ') p++;
        } else break;
      }
    }
  }
  for (int i = 0; i < cnt; ++i) {
    if (ents[i].K == K && ents[i].N == N && ents[i].rs == rs) {
      int m = ents[i].mode;
      return (m >= 1 && m <= 13) ? m : 4;
    }
  }
  return (K >= 1024 ? 2 : 1);  // default = mode4 policy
}

inline int run_opt(const void* A, const void* W, void* C, void* scratch, unsigned int* counters,
                   int M, int K, int N, hipStream_t st, int mode) {
  if (mode == 14) {
    const int s = q4gemvsk::plan_split(K, N);
    const int rs = q4gemvsk::real_split(K, s);
    mode = lookup_table_mode(K, N, rs);
  }
  return run_opt_r3_kernel(A, W, C, scratch, counters, M, K, N, st, mode);
}

'''
out = prefix + new_code + src[end:]
# Ensure sscanf declaration present (<cstdio>)
if "#include <cstdio>" not in out:
    out = "#include <cstdio>\n#include <unistd.h>\n" + out
log_old = "  int mode = e ? atoi(e) : 0;"
log_new = log_old + "\n  static int logged_once = 0; if (!logged_once) { logged_once = 1; const char* tt = getenv(\"Q4_GEMV_OPT_TABLE\"); fprintf(stderr, \"[gemv_opt_r3] pid=%d first_call mode=%d table=%s\\n\", (int)getpid(), mode, tt ? tt : \"(null)\"); fflush(stderr); }"
assert log_old in out
out = out.replace(log_old, log_new, 1)
dst = ROOT / "build_src/gemv_opt_r3.hip"
dst.write_text(out)
print("wrote", dst, len(out), "bytes")
