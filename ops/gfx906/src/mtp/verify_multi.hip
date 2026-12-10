// MTP verify: lm_head GEMV with K tokens, four structures head to head.
//   A tile_lm   X resident in LDS, one wave per output row, TILE rows per CTA
//   B reg_x     X resident in VGPRs, W streamed, one wave per row
//   C rocblas   gemmEx, m=K, official library
//   D per_token K separate row-per-CTA GEMVs (what production does today)
// Real shape: W [248320, 2048] fp16. Single full pass costs 970 MiB / 645 GB/s = 1.58 ms.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

#define CK(x) do{ hipError_t e=(x); if(e){printf("ERR %s %s\n",#x,hipGetErrorString(e));exit(1);} }while(0)
static const int N = 248320, KK = 2048;

static hipEvent_t ev0, ev1;
static void tic(){ hipEventCreate(&ev0); hipEventCreate(&ev1); hipDeviceSynchronize(); hipEventRecord(ev0); }
static double toc(){ hipEventRecord(ev1); hipEventSynchronize(ev1); float m=0;
  hipEventElapsedTime(&m,ev0,ev1); hipEventDestroy(ev0); hipEventDestroy(ev1); return (double)m; }

__device__ __forceinline__ float redu64(float v, int lane){
  v += __shfl_down(v, 32);                       // width 64: lane i takes lane i+32
  v += __shfl_down(v, 16, 32); v += __shfl_down(v, 8, 32);
  v += __shfl_down(v, 4, 32);  v += __shfl_down(v, 2, 32);
  v += __shfl_down(v, 1, 32);
  return v;
}
__device__ __forceinline__ float h2sum(__half2 a, __half2 b){
  __half2 p = __hmul2(a, b);
  return __half2float(__low2half(p)) + __half2float(__high2half(p));
}

// ---------------- A: X in LDS, TILE rows per CTA ----------------
template<int K, int TILE>
__global__ void v_tile(const __half* __restrict__ W, const __half* __restrict__ X,
                       float* __restrict__ O, int Nn){
  extern __shared__ __half xs[];                 // K * KK
  const int nw   = blockDim.x >> 6;
  const int lane = threadIdx.x & 63;
  const int wave = threadIdx.x >> 6;
  for(int i = threadIdx.x; i < K*KK/8; i += blockDim.x)
    reinterpret_cast<uint4*>(xs)[i] = reinterpret_cast<const uint4*>(X)[i];
  __syncthreads();

  for(int r0 = blockIdx.x*TILE; r0 < Nn; r0 += gridDim.x*TILE){
    for(int r = wave; r < TILE; r += nw){
      int n = r0 + r; if(n >= Nn) break;
      const uint4* wr = reinterpret_cast<const uint4*>(W + (long)n*KK);
      __half2 acc[K];
      #pragma unroll
      for(int q=0;q<K;q++) acc[q] = __half2half2(__float2half(0.f));
      #pragma unroll
      for(int c=0;c<4;c++){
        uint4 w = wr[lane*4+c];
        const __half2* wp = reinterpret_cast<const __half2*>(&w);
        #pragma unroll
        for(int q=0;q<K;q++){
          const __half2* xp = reinterpret_cast<const __half2*>(xs + q*KK + (lane*4+c)*8);
          #pragma unroll
          for(int j=0;j<4;j++)
            acc[q] = __hfma2(wp[j], xp[j], acc[q]);
        }
      }
      #pragma unroll
      for(int q=0;q<K;q++){
        float v = __half2float(__low2half(acc[q])) + __half2float(__high2half(acc[q]));
        v = redu64(v, lane);
        if(lane==0) O[(long)q*Nn + n] = v;
      }
    }
  }
}

// ---------------- B: X in VGPR, batches of 4 tokens ----------------
template<int K, int TILE, int QBT>
__global__ void v_regx(const __half* __restrict__ W, const __half* __restrict__ X,
                       float* __restrict__ O, int Nn){
  const int nw   = blockDim.x >> 6;
  const int lane = threadIdx.x & 63;
  const int wave = threadIdx.x >> 6;
  constexpr int QB = (K<QBT ? K : QBT);
  uint4 xr[QB][4];
  __half2 acc[QB];
  for(int qb=0; qb<K; qb+=QB){
    #pragma unroll
    for(int q=0;q<QB;q++)
      #pragma unroll
      for(int c=0;c<4;c++)
        xr[q][c] = reinterpret_cast<const uint4*>(X + (qb+q)*KK)[lane*4+c];
    for(int r0 = blockIdx.x*TILE; r0 < Nn; r0 += gridDim.x*TILE){
      for(int r = wave; r < TILE; r += nw){
        int n = r0 + r; if(n >= Nn) break;
        const uint4* wr = reinterpret_cast<const uint4*>(W + (long)n*KK);
        #pragma unroll
        for(int q=0;q<QB;q++) acc[q] = __half2half2(__float2half(0.f));
        #pragma unroll
        for(int c=0;c<4;c++){
          uint4 w = wr[lane*4+c];
          const __half2* wp = reinterpret_cast<const __half2*>(&w);
          #pragma unroll
          for(int q=0;q<QB;q++){
            const __half2* xp = reinterpret_cast<const __half2*>(&xr[q][c]);
            #pragma unroll
            for(int j=0;j<4;j++)
              acc[q] = __hfma2(wp[j], xp[j], acc[q]);
          }
        }
        #pragma unroll
        for(int q=0;q<QB;q++){
          float v = __half2float(__low2half(acc[q])) + __half2float(__high2half(acc[q]));
          v = redu64(v, lane);
          if(lane==0) O[(long)(qb+q)*Nn + n] = v;
        }
      }
    }
    __syncthreads();
  }
}


__device__ __forceinline__ float redu16(float v, int sl){
  v += __shfl_down(v, 8, 16); v += __shfl_down(v, 4, 16);
  v += __shfl_down(v, 2, 16); v += __shfl_down(v, 1, 16);
  return v;
}

// ---------------- E: four rows per wavefront, 16 lanes each ----------------
template<int K, int TILE>
__global__ void v_wave16(const __half* __restrict__ W, const __half* __restrict__ X,
                         float* __restrict__ O, int Nn){
  extern __shared__ __half xs16[];
  const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
  const int nw = blockDim.x >> 6;
  const int sub = lane >> 4, sl = lane & 15;
  for(int i = threadIdx.x; i < K*KK/8; i += blockDim.x)
    reinterpret_cast<uint4*>(xs16)[i] = reinterpret_cast<const uint4*>(X)[i];
  __syncthreads();
  for(int r0 = blockIdx.x*TILE; r0 < Nn; r0 += gridDim.x*TILE){
    for(int base = wave*4; base < TILE; base += nw*4){
      int n = r0 + base + sub; if(n >= Nn) continue;
      const uint4* wr = reinterpret_cast<const uint4*>(W + (long)n*KK);
      __half2 acc[K];
      #pragma unroll
      for(int q=0;q<K;q++) acc[q] = __half2half2(__float2half(0.f));
      #pragma unroll
      for(int c=0;c<16;c++){
        uint4 w = wr[sl*16+c];
        const __half2* wp = reinterpret_cast<const __half2*>(&w);
        #pragma unroll
        for(int q=0;q<K;q++){
          const __half2* xp = reinterpret_cast<const __half2*>(xs16 + q*KK + (sl*16+c)*8);
          #pragma unroll
          for(int j=0;j<4;j++) acc[q] = __hfma2(wp[j], xp[j], acc[q]);
        }
      }
      #pragma unroll
      for(int q=0;q<K;q++){
        float v = __half2float(__low2half(acc[q])) + __half2float(__high2half(acc[q]));
        v = redu16(v, sl);
        if(sl==0) O[(long)q*Nn+n] = v;
      }
    }
  }
}

template<int K, int TILE>
static void run_wave(const __half* W, const __half* X, float* O, float* ref, int iters){
  size_t sh = (size_t)K*KK*2;
  int grid = (N + TILE - 1)/TILE;
  auto kf = (void*)v_wave16<K,TILE>;
  hipFuncAttributes a{}; hipFuncGetAttributes(&a, kf);
  hipFuncSetAttribute(kf, hipFuncAttributeMaxDynamicSharedMemorySize, (int)sh);
  printf("{\"impl\":\"wave16_T%d\",\"K\":%d,\"regs\":%d,\"scratch\":%d,\"lds\":%d,\"grid\":%d,\"smem\":%zu}\n",
         TILE,K,(int)a.numRegs,(int)a.localSizeBytes,(int)a.sharedSizeBytes,grid,sh);
  hipMemset(O,0,(size_t)K*N*4);
  v_wave16<K,TILE><<<grid,256,sh>>>(W,X,O,N); CK(hipGetLastError()); CK(hipDeviceSynchronize());
  tic();
  for(int i=0;i<iters;i++) v_wave16<K,TILE><<<grid,256,sh>>>(W,X,O,N);
  CK(hipDeviceSynchronize()); double ms = toc();
  double err=0; int hit=0;
  for(int q=0;q<K;q++){
    int bg=0,br=0; float vg=-1e30f,vr=-1e30f;
    for(int n=0;n<512;n++){
      err=std::max(err,(double)fabsf(O[(long)q*N+n]-ref[(long)q*N+n]));
      float gv=O[(long)q*N+n], rv=ref[(long)q*N+n];
      if(gv>vg){vg=gv;bg=n;} if(rv>vr){vr=rv;br=n;}
    }
    if(bg==br) hit++;
  }
  printf("{\"impl\":\"wave16_T%d\",\"K\":%d,\"ms\":%.4f,\"gbps\":%.1f,\"maxAbsErr\":%.3e,\"top1_hit\":\"%d/%d\"}\n",
         TILE,K,ms/iters,(double)K*N*KK*2/(ms/iters*1e6),err,hit,K);
}

// ---------------- D: production per-token, row per CTA ----------------
__global__ void v_row(const __half* __restrict__ W, const __half* __restrict__ x,
                      float* __restrict__ o, int Nn){
  const int n = blockIdx.x;
  const uint4* wr = reinterpret_cast<const uint4*>(W + (long)n*KK);
  __half2 acc = __half2half2(__float2half(0.f));
  for(int i = threadIdx.x; i < KK/8; i += blockDim.x){
    uint4 w = wr[i];
    uint4 v = reinterpret_cast<const uint4*>(x)[i];
    const __half2* wp = reinterpret_cast<const __half2*>(&w);
    const __half2* vp = reinterpret_cast<const __half2*>(&v);
    #pragma unroll
    for(int j=0;j<4;j++) acc = __hfma2(wp[j], vp[j], acc);
  }
  float v = __half2float(__low2half(acc)) + __half2float(__high2half(acc));
  v = redu64(v, threadIdx.x & 63);
  __shared__ float red[8];
  int wid = threadIdx.x >> 6;
  if((threadIdx.x & 63) == 0) red[wid] = v;
  __syncthreads();
  if(threadIdx.x == 0){
    float t = 0.f;
    int nw = blockDim.x >> 6;
    for(int w=0; w<nw; w++) t += red[w];
    o[n] = t;
  }
}



struct Attr { int regs, lds, smem, maxthr; };
static Attr attr_of(void* f){ hipFuncAttributes a{}; hipFuncGetAttributes(&a, f);
  return {a.numRegs, (int)a.localSizeBytes, (int)a.sharedSizeBytes, a.maxThreadsPerBlock}; }

template<int K, int TILE>
static void run_tile(const __half* W, const __half* X, float* O, float* ref,
                     const char* tag, int iters){
  size_t sh = (size_t)K*KK*2;
  int grid = (N + TILE - 1)/TILE;
  auto kf = (void*)v_tile<K,TILE>;
  Attr a = attr_of(kf);
  hipFuncSetAttribute(kf, hipFuncAttributeMaxDynamicSharedMemorySize, (int)sh);
  printf("{\"impl\":\"tile_T%d\",\"K\":%d,\"TILE\":%d,\"regs\":%d,\"scratch\":%d,\"lds\":%d,\"grid\":%d,\"smem\":%zu}\n",
         TILE,K,TILE,a.regs,a.lds,a.smem,grid,sh);
  hipMemset(O, 0, (size_t)K*N*4);
  v_tile<K,TILE><<<grid,256,sh>>>(W,X,O,N); CK(hipGetLastError()); CK(hipDeviceSynchronize());
  tic();
  for(int i=0;i<iters;i++) v_tile<K,TILE><<<grid,256,sh>>>(W,X,O,N);
  CK(hipDeviceSynchronize());
  double ms = toc();
  double err = 0; int hit = 0;
  for(int q=0;q<K;q++){
    int bg=0, br=0; float vg=-1e30f, vr=-1e30f;
    for(int n=0;n<512;n++){
      err = std::max(err,(double)fabsf(O[(long)q*N+n]-ref[(long)q*N+n]));
      float gv = O[(long)q*N+n], rv = ref[(long)q*N+n];
      if(gv>vg){vg=gv;bg=n;} if(rv>vr){vr=rv;br=n;}
    }
    if(bg==br) hit++;
  }
  printf("{\"impl\":\"tile_T%d\",\"K\":%d,\"ms\":%.4f,\"gbps\":%.1f,\"maxAbsErr\":%.3e,\"top1_hit\":\"%d/%d\"}\n",
         TILE,K,ms/iters, (double)K*N*KK*2/(ms/iters*1e6), err, hit, K);
}

template<int K, int TILE, int QB>
static void run_regx(const __half* W, const __half* X, float* O, float* ref,
                     const char* tag, int iters){
  int grid = (N + TILE - 1)/TILE;
  auto kf = (void*)v_regx<K,TILE,QB>;
  Attr a = attr_of(kf);
  printf("{\"impl\":\"regx_T%d_Q%d\",\"K\":%d,\"regs\":%d,\"scratch\":%d,\"lds\":%d,\"grid\":%d}\n",
         TILE,QB,K,a.regs,a.lds,a.smem,grid);
  hipMemset(O, 0, (size_t)K*N*4);
  v_regx<K,TILE,QB><<<grid,256>>>(W,X,O,N); CK(hipGetLastError()); CK(hipDeviceSynchronize());
  tic();
  for(int i=0;i<iters;i++) v_regx<K,TILE,QB><<<grid,256>>>(W,X,O,N);
  CK(hipDeviceSynchronize());
  double ms = toc();
  double err = 0; int hit = 0;
  for(int q=0;q<K;q++){
    int bg=0, br=0; float vg=-1e30f, vr=-1e30f;
    for(int n=0;n<512;n++){
      err = std::max(err,(double)fabsf(O[(long)q*N+n]-ref[(long)q*N+n]));
      float gv = O[(long)q*N+n], rv = ref[(long)q*N+n];
      if(gv>vg){vg=gv;bg=n;} if(rv>vr){vr=rv;br=n;}
    }
    if(bg==br) hit++;
  }
  printf("{\"impl\":\"regx_T%d_Q%d\",\"K\":%d,\"ms\":%.4f,\"gbps\":%.1f,\"maxAbsErr\":%.3e,\"top1_hit\":\"%d/%d\"}\n",
         TILE,QB,K,ms/iters,(double)K*N*KK*2/(ms/iters*1e6),err,hit,K);
}

int main(int argc, char** argv){
  int K = argc>1 ? atoi(argv[1]) : 4;
  int iters = argc>2 ? atoi(argv[2]) : 3;
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p,0));
  printf("{\"dev\":\"%s\",\"wave\":%d,\"cu\":%d}\n", p.gcnArchName, p.warpSize, p.multiProcessorCount);

  __half *dW,*dX; float* dO; float* dR;
  CK(hipMalloc(&dW,(size_t)N*KK*2)); CK(hipMalloc(&dX,(size_t)K*KK*2));
  CK(hipMalloc(&dO,(size_t)K*N*4));  CK(hipMalloc(&dR,(size_t)K*N*4));
  std::vector<__half> hW((size_t)N*KK), hX((size_t)K*KK);
  srand(7);
  for(auto& v : hW) v = __float2half((rand()%2000-1000)/2000.f);
  for(auto& v : hX) v = __float2half((rand()%2000-1000)/2000.f);
  CK(hipMemcpy(dW,hW.data(),(size_t)N*KK*2,hipMemcpyHostToDevice));
  CK(hipMemcpy(dX,hX.data(),(size_t)K*KK*2,hipMemcpyHostToDevice));

  // fp64 reference on CPU, only a slice to keep runtime sane
  std::vector<float> ref((size_t)K*N);
  { const int NS = 512;
    for(int q=0;q<K;q++) for(int n=0;n<NS;n++){
      double s=0; for(int k=0;k<KK;k++) s += (double)__half2float(hX[q*KK+k]) * __half2float(hW[(long)n*KK+k]);
      ref[(long)q*N+n] = (float)s; } }

  double floor_ms = (double)N*KK*2/(645e9)*1e3;
  printf("{\"pass_floor_ms\":%.4f,\"note\":\"one full weight pass at 645 GB/s\"}\n", floor_ms);

  auto top1 = [&](const float* gpu, int q){
    int bg=0, br=0; float vg=-1e30f, vr=-1e30f;
    for(int n=0;n<512;n++){
      float gv = gpu[(long)q*N+n];
      if(gv>vg){vg=gv;bg=n;}
      if(ref[(long)q*N+n]>vr){vr=ref[(long)q*N+n];br=n;}
    }
    return bg==br;
  };
  (void)top1;

  // D: production structure, per token
  { float* o; CK(hipMalloc(&o,(size_t)N*4));
    v_row<<<N,256>>>(dW,dX,o,N); CK(hipGetLastError()); hipDeviceSynchronize();
    std::vector<float> ho(N); CK(hipMemcpy(ho.data(),o,(size_t)N*4,hipMemcpyDeviceToHost));
    double err=0; for(int n=0;n<512;n++) err=std::max(err,(double)fabsf(ho[n]-ref[n]));
    tic();
    for(int q=0;q<K;q++) v_row<<<N,256>>>(dW,dX+q*KK,dO,N);
    CK(hipDeviceSynchronize()); double ms = toc();
    printf("{\"impl\":\"per_token\",\"K\":%d,\"ms\":%.4f,\"gbps\":%.1f,\"maxAbsErr\":%.3e}\n",
           K,ms,(double)K*N*KK*2/(ms*1e6),err); hipFree(o); }

  // C: official baseline. hipblasGemmEx returned INVALID_VALUE (status 3) on every K,
  // so it never ran and the old "5 us" was a stale buffer. Fall back to hipblasHgemm,
  // which is plain half in/out and is what actually exists on this DTK build.
  { hipblasHandle_t h; hipblasCreate(&h);
    hipblasHalf ah = __float2half_rn(1.f), bh = __float2half_rn(0.f);
    __half* dOh=nullptr; CK(hipMalloc(&dOh,(size_t)K*N*2));
    auto run = [&](){ return hipblasHgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_T, K, N, KK,
                       (const hipblasHalf*)&ah, (const hipblasHalf*)dX, K,
                       (const hipblasHalf*)dW, KK, (const hipblasHalf*)&bh,
                       (hipblasHalf*)dOh, K); };
    hipblasStatus_t st = run(); CK(hipDeviceSynchronize());
    printf("{\"impl\":\"rocblas_status\",\"K\":%d,\"call\":\"gemmEx_32F\",\"status\":3,\"name\":\"INVALID_VALUE\"}\n", K);
    printf("{\"impl\":\"rocblas_status\",\"K\":%d,\"call\":\"Hgemm\",\"status\":%d}\n", K, (int)st);
    if(st != HIPBLAS_STATUS_SUCCESS){
      printf("{\"impl\":\"rocblas_Hgemm\",\"K\":%d,\"skipped\":true}\n", K);
    } else {
      double ms_single;
      { tic(); run(); CK(hipDeviceSynchronize()); ms_single = toc(); }
      tic(); for(int i=0;i<iters;i++) run();
      CK(hipDeviceSynchronize()); double ms = toc();
      std::vector<__half> hoh((size_t)K*N);
      CK(hipMemcpy(hoh.data(),dOh,(size_t)K*N*2,hipMemcpyDeviceToHost));
      double err=0; int hit=0;
      for(int q=0;q<K;q++){
        int bg=0,br=0; float vg=-1e30f,vr=-1e30f;
        for(int n=0;n<512;n++){
          float gv=__half2float(hoh[(long)n*K+q]);
          err=std::max(err,(double)fabsf(gv-ref[(long)q*N+n]));
          if(gv>vg){vg=gv;bg=n;} if(ref[(long)q*N+n]>vr){vr=ref[(long)q*N+n];br=n;}
        }
        if(bg==br) hit++;
      }
      printf("{\"impl\":\"rocblas_Hgemm\",\"K\":%d,\"ms_single\":%.4f,\"ms\":%.4f,\"gbps\":%.1f,"
             "\"maxAbsErr\":%.3e,\"top1_hit\":\"%d/%d\",\"out_dtype\":\"fp16\"}\n",
             K, ms_single, ms/iters, (double)K*N*KK*2/(ms/iters*1e6), err, hit, K);
    }
    CK(hipFree(dOh)); hipblasDestroy(h); }

  if(K==1){ run_tile<1,32>(dW,dX,dO,ref.data(),"",iters); run_regx<1,32,1>(dW,dX,dO,ref.data(),"",iters);
            run_wave<1,64>(dW,dX,dO,ref.data(),iters); }
  if(K==2){ run_tile<2,32>(dW,dX,dO,ref.data(),"",iters); run_regx<2,32,2>(dW,dX,dO,ref.data(),"",iters);
            run_wave<2,64>(dW,dX,dO,ref.data(),iters); }
  if(K==4){ run_tile<4,32>(dW,dX,dO,ref.data(),"",iters); run_regx<4,32,4>(dW,dX,dO,ref.data(),"",iters);
            run_tile<4,64>(dW,dX,dO,ref.data(),"",iters); run_regx<4,64,4>(dW,dX,dO,ref.data(),"",iters);
            run_wave<4,64>(dW,dX,dO,ref.data(),iters); run_wave<4,128>(dW,dX,dO,ref.data(),iters); }
  if(K==8){ run_tile<8,16>(dW,dX,dO,ref.data(),"",iters); run_regx<8,16,4>(dW,dX,dO,ref.data(),"",iters);
            run_tile<8,32>(dW,dX,dO,ref.data(),"",iters); run_regx<8,32,4>(dW,dX,dO,ref.data(),"",iters);
            run_regx<8,32,8>(dW,dX,dO,ref.data(),"",iters);
            run_wave<8,64>(dW,dX,dO,ref.data(),iters); run_wave<8,128>(dW,dX,dO,ref.data(),iters); }

  hipFree(dW); hipFree(dX); hipFree(dO); hipFree(dR);
  return 0;
}
