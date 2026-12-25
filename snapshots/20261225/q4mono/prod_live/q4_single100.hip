// Single-request TP2 candidates. No allocation or host reads in a graph.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>
#include "q4_gemv_bf16_nt_splitk_fused.hip"
namespace single100 {
using B = uint16_t;
__device__ inline float fp(B b) { return __uint_as_float(uint32_t(b) << 16); }
__device__ inline B bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffU) > 0x7f800000U) return B((u >> 16) | 0x40);
    return B((u + 0x7fffU + ((u >> 16) & 1)) >> 16);
}
__device__ inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
union Pack { uint4 u; B x[8]; };

// K=256 has one split in the installed GEMV plan. Preserve its two
// accumulators, shuffle tree and BF16 output boundary, without materializing
// the 8192-wide gate. Each CTA handles two columns across all four branches.
template<int M>
__global__ void hc(const B* lora, const B* weight, const B* x, B* y, int stride) {
    __shared__ float partial[8][M];
    int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    int j = 2 * blockIdx.x + (wave >> 2), branch = wave & 3;
    int col = j + branch * 2048;
    Pack w;
    w.u = reinterpret_cast<const uint4*>(weight + col * 256)[lane];
    #pragma unroll
    for (int r=0; r<M; ++r) {
        Pack a;
        a.u = reinterpret_cast<const uint4*>(lora + r*stride)[lane];
        float even=0, odd=0;
        #pragma unroll
        for (int i=0;i<8;i+=2) {
            even=fmaf(fp(a.x[i]),fp(w.x[i]),even);
            odd=fmaf(fp(a.x[i+1]),fp(w.x[i+1]),odd);
        }
        float v=even+odd;
        #pragma unroll
        for(int d=16;d;d>>=1) v+=__shfl_down(v,d,32);
        if (!lane) partial[wave][r]=fp(bf(0.f+v));
    }
    __syncthreads();
    if(threadIdx.x < 2*M) {
        int c=threadIdx.x/M, r=threadIdx.x%M;
        int out=2*blockIdx.x+c;
        float s=0.f;
        #pragma unroll
        for(int h=0;h<4;++h)
            s=fmaf(sigmoid(partial[4*c+h][r]),fp(x[r*8192+h*2048+out]),s);
        y[r*2048+out]=bf(s*.25f);
    }
    return;
}

struct Params {
    const B *x, *w, *a, *b;
    const float *log_a;
    const void *dt;
    void *conv;
    float *ssm;
    B *out;
    const int *slots, *accepted, *cu;
    int64_t xs, cs, cd, ct, ss, as, bs;
    int nc, ns, dt_fp32, conv_fp32;
};
__device__ inline bool valid(const Params& p) {
    int n=*p.accepted;
    if(n<1 || n>3 || p.cu[0]!=0 || p.cu[1]!=3 ||
       p.slots[0]<=0 || p.slots[0]>=p.nc) return false;
    #pragma unroll
    for(int i=0;i<3;i++) if(p.slots[i]<0 || p.slots[i]>=p.ns) return false;
    return p.slots[n-1]>0;
}
__device__ inline float hist(const Params& p,int c,int t) {
    int64_t off=p.slots[0]*p.cs+c*p.cd+t*p.ct;
    return p.conv_fp32 ? ((float*)p.conv)[off] : fp(((B*)p.conv)[off]);
}
__device__ inline float conv(const Params& p,int c,int t,int start) {
    float z=0;
    #pragma unroll
    for(int k=0;k<4;++k) {
        int u=t+k-3;
        float x=u<0 ? hist(p,c,start+t+k) : fp(p.x[u*p.xs+c]);
        z=fmaf(x,fp(p.w[c*4+k]),z);
    }
    return fp(bf(z/(1.f+expf(-z))));
}
__device__ inline float norm(float v,float* tmp) {
    int tid=threadIdx.x;
    float x=v*v;
    #pragma unroll
    for(int i=16;i;i>>=1) x+=__shfl_xor(x,i,32);
    if((tid&31)==0) tmp[tid>>5]=x;
    __syncthreads();
    return v*rsqrtf(((tmp[0]+tmp[1])+(tmp[2]+tmp[3]))+1.e-6f);
}
// 128 independent CTAs. Each owns 16 V rows, 8 lanes per row, all K.
// Every step stores its own speculative state. No cross-CTA history writes.
__global__ void spec3(Params p) {
    if(!valid(p)) return;
    int tid=threadIdx.x,h=blockIdx.y,r=16*blockIdx.x+tid/8,lane=tid&7;
    int start=*p.accepted-1;
    int offset=(h*128+r)*128+16*lane;
    float s[16];
    #pragma unroll
    for(int i=0;i<16;i++) s[i]=p.ssm[p.slots[start]*p.ss+offset+i];
    __shared__ float q[128],k[128],sum[8],v[16],gate[2];
    for(int t=0;t<3;t++) {
        int c=(h/2)*128+tid;
        float q0=conv(p,c,t,start), k0=conv(p,c+1024,t,start);
        q[tid]=norm(q0,sum)*0.08838834764831845f;
        k[tid]=norm(k0,sum+4);
        if(tid<16) v[tid]=conv(p,2048+h*128+16*blockIdx.x+tid,t,start);
        if(!tid) {
            float dt=p.dt_fp32 ? ((const float*)p.dt)[h] : fp(((const B*)p.dt)[h]);
            float u=fp(p.a[t*p.as+h])+dt;
            gate[0]=expf(-expf(p.log_a[h])*(u<=20.f ? logf(1.f+expf(u)) : u));
            gate[1]=sigmoid(fp(p.b[t*p.bs+h]));
        }
        __syncthreads();
        float dot=0;
        #pragma unroll
        for(int i=0;i<16;i++){
            s[i]*=gate[0];
            dot=fmaf(s[i],k[16*lane+i],dot);
        }
        #pragma unroll
        for(int d=4;d;d>>=1) dot+=__shfl_xor(dot,d,8);
        float diff=(v[tid/8]-dot)*gate[1],result=0;
        #pragma unroll
        for(int i=0;i<16;i++){
            s[i]=fmaf(diff,k[16*lane+i],s[i]);
            if(p.slots[t]>0) p.ssm[p.slots[t]*p.ss+offset+i]=s[i];
            result=fmaf(s[i],q[16*lane+i],result);
        }
        #pragma unroll
        for(int d=4;d;d>>=1) result+=__shfl_xor(result,d,8);
        if(!lane) p.out[(t*16+h)*128+r]=bf(result);
        __syncthreads();
    }
}
// Shift history only once, after all readers (including both V heads per Q/K).
__global__ void commit5(Params p) {
    if(!valid(p)) return;
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    int n=*p.accepted;
    float a=hist(p,c,n), b=hist(p,c,n+1);
    #pragma unroll
    for(int i=0;i<5;++i){
        float f=i==0?a:i==1?b:fp(p.x[(i-2)*p.xs+c]);
        int64_t off=p.slots[0]*p.cs+c*p.cd+i*p.ct;
        if(p.conv_fp32) ((float*)p.conv)[off]=f;
        else ((B*)p.conv)[off]=bf(f);
    }
}
} // namespace
using namespace single100;
extern "C" int q4_single100_abi(){return 1;}
extern "C" int q4_hc_up_nt(const B* l,const B* w,const B* x,B* o,int m,int stride,hipStream_t st){
    if(!l||!w||!x||!o||stride<256||stride%8) return -1;
    if(m==1) hc<1><<<1024,256,0,st>>>(l,w,x,o,stride);
    else if(m==2) hc<2><<<1024,256,0,st>>>(l,w,x,o,stride);
    else if(m==3) hc<3><<<1024,256,0,st>>>(l,w,x,o,stride);
    else return -2;
    return (int)hipGetLastError();
}
extern "C" int q4_gdn_spec3(const Params* host, hipStream_t st){
    if(!host) return -1;
    spec3<<<dim3(8,16),128,0,st>>>(*host);
    auto rc=hipGetLastError();
    if(rc!=hipSuccess) return (int)rc;
    commit5<<<16,256,0,st>>>(*host);
    return (int)hipGetLastError();
}
extern "C" int q4_params_bytes(){return sizeof(Params);}


// Reuse the Linear method's graph-resident workspace and counters.
extern "C" int q4_hc_down(const void* x, const void* w, void* y, void* scratch,
                          unsigned int* counters, int rows, int cols, hipStream_t stream) {
    constexpr int width = 8192;
    if (rows < 1 || rows > 3 || (cols != 256 && cols != 272) ||
        !x || !w || !y || !scratch || !counters) return -1;
    int split, kper;
    const int rc = q4_gemv_splitk_plan(width, cols, &split, &kper);
    if (rc != 0 || split < 2) return -2;
    if (rows == 1)
        q4gemvsk::launch_fused_cg<1, true>(x,w,(float*)scratch,y,counters,rows,width,cols,kper,split,stream);
    else if (rows == 2)
        q4gemvsk::launch_fused_cg<2, true>(x,w,(float*)scratch,y,counters,rows,width,cols,kper,split,stream);
    else
        q4gemvsk::launch_fused_cg<4, true>(x,w,(float*)scratch,y,counters,rows,width,cols,kper,split,stream);
    return (int)hipGetLastError();
}

