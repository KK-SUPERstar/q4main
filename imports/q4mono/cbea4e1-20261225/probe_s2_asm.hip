#include <hip/hip_runtime.h>
#include <cstdint>
#include <math.h>
#pragma clang fp contract(off)
namespace p2ns {
constexpr int NCTA=240, NTHR=512, HIDDEN=2048, HC=4, HC_DIM=8192, LORA=256, MAXM=4;
__device__ __forceinline__ float to_f(uint16_t b){return __uint_as_float((uint32_t)b<<16);}
__device__ __forceinline__ uint16_t from_f(float f){uint32_t u=__float_as_uint(f); return (uint16_t)((u+0x7FFFu+((u>>16)&1u))>>16);}
__device__ __forceinline__ float sigmoid(float x){ return 1.f/(1.f+__expf(-x)); }
template<int MT> __global__ void k(const uint16_t* lora,const uint16_t* wup,const uint16_t* xn,float* gate_out,float* sig_out,uint16_t* bi_out,float* term_out,float* sum_out,int M){
  const int cta=blockIdx.x, tid=threadIdx.x;
  const int s2_lane=tid&31, s2_warp=tid>>5, s2_j=s2_warp*NCTA+cta;
  if(s2_j>=HIDDEN) return;
  const int kbase=s2_lane<<3; float lf[MT][8];
  for(int m=0;m<MT;++m){uint4 l4=*reinterpret_cast<const uint4*>(lora+(size_t)m*LORA+kbase); const uint16_t* lp=reinterpret_cast<const uint16_t*>(&l4); for(int i=0;i<8;++i) lf[m][i]=to_f(lp[i]);}
  float sum[MT]; for(int m=0;m<MT;++m) sum[m]=0.f;
  for(int s=0;s<HC;++s){
    uint4 w4=*reinterpret_cast<const uint4*>(wup+(size_t)(s*HIDDEN+s2_j)*LORA+kbase); const uint16_t* wp=reinterpret_cast<const uint16_t*>(&w4);
    for(int m=0;m<MT;++m){ if(m>=M) continue; float a0=0.f,a1=0.f;
      for(int i=0;i<8;i+=2){a0=fmaf(lf[m][i],to_f(wp[i]),a0); a1=fmaf(lf[m][i+1],to_f(wp[i+1]),a1);}
      float v=a0+a1;
      for(int off=16;off>0;off>>=1) v+=__shfl_down(v,off,32);
      if(s2_lane==0){ float acc0=0.f; acc0=__fadd_rn(acc0,v); const float gbf=to_f(from_f(acc0));
        const float sg=sigmoid(gbf);
        gate_out[((size_t)m*HC+s)*HIDDEN+s2_j]=gbf;
        sig_out[((size_t)m*HC+s)*HIDDEN+s2_j]=sg;
        float term=__fmul_rn(sg,to_f(xn[(size_t)m*HC_DIM+s*HIDDEN+s2_j])); asm volatile("" : "+v"(term));
        term_out[((size_t)m*HC+s)*HIDDEN+s2_j]=term;
        const float prev=sum[m];
        sum[m]=__fadd_rn(prev,term);
        if(m==1 && s2_j==172) printf("DBG m=%d s=%d prev=%.9g(0x%08x) term=%.9g(0x%08x) new=%.9g(0x%08x) sg=0x%08x\n",m,s,prev,__float_as_uint(prev),term,__float_as_uint(term),sum[m],__float_as_uint(sum[m]),__float_as_uint(sg));
      }
    }
  }
  if(s2_lane==0){ for(int m=0;m<MT;++m){ if(m<M){ sum_out[(size_t)m*HIDDEN+s2_j]=sum[m]; bi_out[(size_t)m*HIDDEN+s2_j]=from_f(__fmul_rn(sum[m],0.25f)); } } }
}
}
extern "C" int probe_s2(const void* lora,const void* wup,const void* xn,void* gate,void* sig,void* bi,void* term,void* sum,int M,void* st){
  dim3 g(240), b(512);
  if(M==1) p2ns::k<1><<<g,b,0,(hipStream_t)st>>>((const uint16_t*)lora,(const uint16_t*)wup,(const uint16_t*)xn,(float*)gate,(float*)sig,(uint16_t*)bi,(float*)term,(float*)sum,M);
  else if(M==2) p2ns::k<2><<<g,b,0,(hipStream_t)st>>>((const uint16_t*)lora,(const uint16_t*)wup,(const uint16_t*)xn,(float*)gate,(float*)sig,(uint16_t*)bi,(float*)term,(float*)sum,M);
  else if(M==3) p2ns::k<3><<<g,b,0,(hipStream_t)st>>>((const uint16_t*)lora,(const uint16_t*)wup,(const uint16_t*)xn,(float*)gate,(float*)sig,(uint16_t*)bi,(float*)term,(float*)sum,M);
  else p2ns::k<4><<<g,b,0,(hipStream_t)st>>>((const uint16_t*)lora,(const uint16_t*)wup,(const uint16_t*)xn,(float*)gate,(float*)sig,(uint16_t*)bi,(float*)term,(float*)sum,M);
  return 0;
}
