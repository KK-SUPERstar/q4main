// dlopen-level check of the three shared libraries, the way the python layer
// loads them. Verifies symbol resolution, dispatch choice, and numerics.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <dlfcn.h>
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>

#define CK(x) do{ hipError_t e=(x); if(e){printf("ERR %s %s\n",#x,hipGetErrorString(e));continue;} }while(0)

typedef int (*gemv_fn)(const void*,const void*,void*,int,int,int*);
typedef int (*gdn_fn)(const void*,const void*,const void*,const void*,const void*,const void*,void*,int,int,int,int,void*);
typedef int (*conv_fn)(const void*,const void*,const void*,void*,int,int,int,void*);
typedef int (*moe_fn)(const void*,const void*,void*,int,int,int,int,int,void*);

int main(){
  void *hg=dlopen("lib/libq4gemv.so",RTLD_NOW), *hd=dlopen("lib/libq4gdn.so",RTLD_NOW),
       *hm=dlopen("lib/libq4moe.so",RTLD_NOW);
  printf("{\"dlopen\":{\"gemv\":%d,\"gdn\":%d,\"moe\":%d}}\n", !!hg, !!hd, !!hm);
  if(!hg||!hd||!hm) return 1;
  auto f_gemv=(gemv_fn)dlsym(hg,"q4_gemv_f16");
  auto f_gdn=(gdn_fn)dlsym(hd,"q4_gdn_decode");
  auto f_conv=(conv_fn)dlsym(hd,"q4_gdn_conv1d");
  auto f_moe=(moe_fn)dlsym(hm,"q4_moe_fused");
  printf("{\"dlsym\":{\"gemv\":%d,\"gdn\":%d,\"conv\":%d,\"moe\":%d}}\n",
         !!f_gemv,!!f_gdn,!!f_conv,!!f_moe);
  if(!f_gemv||!f_gdn||!f_conv||!f_moe) return 1;

  // ---- gemv, lm_head shape ----
  { int N=248320,K=2048; __half *W,*x; float* y;
    CK(hipMalloc(&W,(size_t)N*K*2)); CK(hipMalloc(&x,K*2)); CK(hipMalloc(&y,(size_t)N*4));
    std::vector<__half> hw((size_t)N*K), hx(K); std::mt19937 r(1);
    std::uniform_real_distribution<float> U(-1,1);
    for(auto&v:hw) v=__float2half(U(r)); for(auto&v:hx) v=__float2half(U(r));
    CK(hipMemcpy(W,hw.data(),(size_t)N*K*2,hipMemcpyHostToDevice));
    CK(hipMemcpy(x,hx.data(),K*2,hipMemcpyHostToDevice));
    int impl=-1; int rc=f_gemv(W,x,y,N,K,&impl); CK(hipDeviceSynchronize());
    std::vector<float> hy(N); CK(hipMemcpy(hy.data(),y,(size_t)N*4,hipMemcpyDeviceToHost));
    double e=0; for(int n=0;n<4;n++){double s=0;for(int k=0;k<K;k++)s+=(double)__half2float(hw[(size_t)n*K+k])*__half2float(hx[k]);e=std::max(e,fabs(hy[n]-s));}
    hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b);
    for(int i=0;i<3;i++) f_gemv(W,x,y,N,K,&impl); CK(hipDeviceSynchronize());
    hipEventRecord(a); for(int i=0;i<20;i++) f_gemv(W,x,y,N,K,&impl);
    hipEventRecord(b); hipEventSynchronize(b); float ms=0; hipEventElapsedTime(&ms,a,b);
    printf("{\"op\":\"gemv\",\"N\":%d,\"K\":%d,\"rc\":%d,\"impl\":%d,\"ms\":%.4f,\"gbps\":%.1f,\"maxAbsErr\":%.3e}\n",
           N,K,rc,impl,ms/20.0,(double)N*K*2/(ms/20.0*1e6),e);
    hipFree(W);hipFree(x);hipFree(y); }

  // ---- gdn decode, split=4 vs split=1 ----
  { int Hv=32,Hk=16,D=128; float *S,*q,*k,*v,*be,*g,*o;
    size_t sz=(size_t)Hv*D*D;
    CK(hipMalloc(&S,sz*4)); CK(hipMalloc(&q,(size_t)Hv*D*4)); CK(hipMalloc(&k,(size_t)Hk*D*4));
    CK(hipMalloc(&v,(size_t)Hv*D*4)); CK(hipMalloc(&be,Hv*4)); CK(hipMalloc(&g,Hv*4)); CK(hipMalloc(&o,(size_t)Hv*D*4));
    std::vector<float> hS(sz); std::mt19937 r(2); std::uniform_real_distribution<float> U(-.1f,.1f);
    for(auto&x:hS) x=U(r);
    std::vector<float> hq(Hv*D),hk(Hk*D),hv(Hv*D),hbe(Hv),hg(Hv),ref((size_t)Hv*D,0.f);
    for(auto&x:hq)x=U(r); for(auto&x:hk)x=U(r); for(auto&x:hv)x=U(r);
    for(auto&x:hbe)x=0.5f; for(auto&x:hg)x=-0.01f;
    // cpu reference for v2/v3 semantics
    for(int h=0;h<Hv;h++){ int hkk=(Hk==Hv)?h:h*Hk/Hv; float dec=expf(hg[h]);
      std::vector<float> kv(D,0.f), dd(D);
      for(int j=0;j<D;j++){ double s=0; for(int i=0;i<D;i++) s+=(double)hS[(size_t)h*D*D+(size_t)i*D+j]*dec*hk[(size_t)hkk*D+i]; kv[j]=(float)s; }
      for(int j=0;j<D;j++) dd[j]=(hv[(size_t)h*D+j]-kv[j])*hbe[h];
      for(int j=0;j<D;j++){ double s=0; for(int i=0;i<D;i++) s+=((double)hS[(size_t)h*D*D+(size_t)i*D+j]*dec+hk[(size_t)hkk*D+i]*dd[j])*hq[(size_t)hkk*D+i]; ref[(size_t)h*D+j]=(float)s; } }
    CK(hipMemcpy(q,hq.data(),Hv*D*4,hipMemcpyHostToDevice)); CK(hipMemcpy(k,hk.data(),Hk*D*4,hipMemcpyHostToDevice));
    CK(hipMemcpy(v,hv.data(),Hv*D*4,hipMemcpyHostToDevice)); CK(hipMemcpy(be,hbe.data(),Hv*4,hipMemcpyHostToDevice));
    CK(hipMemcpy(g,hg.data(),Hv*4,hipMemcpyHostToDevice));
    for(int blk : {128,256}){
      CK(hipMemcpy(S,hS.data(),sz*4,hipMemcpyHostToDevice));
      int rc=f_gdn(S,q,k,v,be,g,o,Hv,Hk,D,blk,NULL); CK(hipDeviceSynchronize());
      std::vector<float> ho((size_t)Hv*D); CK(hipMemcpy(ho.data(),o,(size_t)Hv*D*4,hipMemcpyDeviceToHost));
      double e=0; for(size_t i=0;i<ho.size();i++) e=std::max(e,(double)fabs(ho[i]-ref[i]));
      hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b);
      for(int i=0;i<5;i++) f_gdn(S,q,k,v,be,g,o,Hv,Hk,D,blk,NULL); CK(hipDeviceSynchronize());
      hipEventRecord(a); for(int i=0;i<30;i++) f_gdn(S,q,k,v,be,g,o,Hv,Hk,D,blk,NULL);
      hipEventRecord(b); hipEventSynchronize(b); float ms=0; hipEventElapsedTime(&ms,a,b);
      double bytes=(double)Hv*D*D*4*2+(double)(Hk*D*2+Hv*D*2)*4;
      printf("{\"op\":\"gdn_decode\",\"block\":%d,\"rc\":%d,\"ms\":%.4f,\"gbps\":%.2f,\"maxAbsErr\":%.3e}\n",
             blk,rc,ms/30.0,bytes/(ms/30.0*1e6),e);
    }
    hipFree(S);hipFree(q);hipFree(k);hipFree(v);hipFree(be);hipFree(g);hipFree(o); }

  // ---- moe fused, expert block shape ----
  { int E=4,N=1024,K=2048,M=1; __half *W,*X; float* Y;
    CK(hipMalloc(&W,(size_t)E*N*K*2)); CK(hipMalloc(&X,(size_t)E*M*K*2)); CK(hipMalloc(&Y,(size_t)E*M*N*4));
    std::vector<__half> hw((size_t)E*N*K), hx((size_t)E*M*K); std::mt19937 r(3);
    std::uniform_real_distribution<float> U(-1,1);
    for(auto&v:hw) v=__float2half(U(r)); for(auto&v:hx) v=__float2half(U(r));
    CK(hipMemcpy(W,hw.data(),hw.size()*2,hipMemcpyHostToDevice));
    CK(hipMemcpy(X,hx.data(),hx.size()*2,hipMemcpyHostToDevice));
    int rc=f_moe(W,X,Y,E,N,K,M,1,NULL); CK(hipDeviceSynchronize());
    std::vector<float> hy((size_t)E*M*N); CK(hipMemcpy(hy.data(),Y,hy.size()*4,hipMemcpyDeviceToHost));
    double e=0; for(int ee=0;ee<E;ee++) for(int n=0;n<2;n++){
      double s=0; for(int k=0;k<K;k++) s+=(double)__half2float(hw[((size_t)ee*N+n)*K+k])*__half2float(hx[(size_t)ee*K+k]);
      e=std::max(e,fabs(hy[(size_t)ee*M*N+n]-s)); }
    hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b);
    for(int i=0;i<5;i++) f_moe(W,X,Y,E,N,K,M,1,NULL); CK(hipDeviceSynchronize());
    hipEventRecord(a); for(int i=0;i<30;i++) f_moe(W,X,Y,E,N,K,M,1,NULL);
    hipEventRecord(b); hipEventSynchronize(b); float ms=0; hipEventElapsedTime(&ms,a,b);
    printf("{\"op\":\"moe_fused\",\"E\":%d,\"N\":%d,\"K\":%d,\"M\":%d,\"rc\":%d,\"ms\":%.4f,\"gbps\":%.1f,\"maxAbsErr\":%.3e}\n",
           E,N,K,M,rc,ms/30.0,(double)E*N*K*2/(ms/30.0*1e6),e);
    hipFree(W);hipFree(X);hipFree(Y); }

  printf("{\"done\":true}\n");
  return 0;
}
