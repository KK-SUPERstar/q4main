import os, sys, ctypes, torch
sys.path.insert(0,'/workspace/q4mono')
import real_weights as rw
from vllm.models.qwen4_exp.amd.ops.hc import hc_combine_norm
from vllm.models.qwen4_exp.amd.low_latency_gemm import _load_library
dev=torch.device('cuda:0')
MODEL='/public/home/libaibai2/q4-release-dist/q4-release/q4home/qwen4_vllm/model_qwen4_exp'
cp=rw.Checkpoint(MODEL)
lib=_load_library()
for layer in [int(x) for x in os.environ.get('Q4_LAYERS','40,0,1,39').split(',')]:
  packed=(rw.pack_mtp_layer(cp,0,tp=2,device=dev) if layer==40 else rw.pack_layer(cp,layer,0,tp=2,device=dev))
  hc=packed.hc_mlp; K=hc.w_down.shape[1]; N=hc.w_down.shape[0]
  split=ctypes.c_int(); kper=ctypes.c_int(); lib.q4_gemv_splitk_plan(K,N,ctypes.byref(split),ctypes.byref(kper))
  scratch=torch.empty((split.value*16*N,),dtype=torch.float32,device=dev)
  counters=torch.zeros(((N+7)//8,),dtype=torch.int32,device=dev)
  for M in [1,2,3,4]:
    tot=0; neq_tot=0
    for seed in range(8):
      torch.manual_seed(1000+layer*100+M*10+seed)
      res=(torch.randn(M,8192,device=dev)*0.5).to(torch.bfloat16).contiguous()
      attn=(torch.randn(M,2048,device=dev)*0.5).to(torch.bfloat16).contiguous()
      inj=(torch.randn(M,4,device=dev)*0.2).to(torch.bfloat16).contiguous()
      ro,xn=hc_combine_norm(res,attn,inj,hc.norm,1e-6,4)
      a=torch.nn.functional.linear(xn,hc.w_down)
      b=torch.empty((M,N),dtype=torch.bfloat16,device=dev); st=ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
      rc=lib.q4_gemv_bf16_nt_splitk_fused_cg(xn.data_ptr(),hc.w_down.data_ptr(),b.data_ptr(),scratch.data_ptr(),counters.data_ptr(),M,K,N,st); assert rc==0
      torch.cuda.synchronize()
      neq=int((a.view(torch.int16)!=b.view(torch.int16)).sum())
      tot+=M*N; neq_tot+=neq
      if neq:
        idx=(a.view(torch.int16)!=b.view(torch.int16)).nonzero()[0]; i,j=int(idx[0]),int(idx[1]);
        print(f'layer{layer} M{M} seed{seed} neq={neq}/{M*N} first=({i},{j}) blas={float(a[i,j])} split={float(b[i,j])} ulp={int(a[i,j].view(torch.int16))-int(b[i,j].view(torch.int16))}')
    print(f'summary layer{layer} M{M} neq={neq_tot}/{tot} split={split.value} kper={kper.value}')
  del packed
cp.close()
