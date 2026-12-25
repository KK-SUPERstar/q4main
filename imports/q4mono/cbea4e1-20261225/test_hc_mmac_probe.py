import os, sys, ctypes, torch
sys.path.insert(0,'/workspace/q4mono')
import real_weights as rw
from vllm.models.qwen4_exp.amd.ops.hc import hc_combine_norm
dev=torch.device('cuda:0')
MODEL='/public/home/libaibai2/q4-release-dist/q4-release/q4home/qwen4_vllm/model_qwen4_exp'
cp=rw.Checkpoint(MODEL); layer=int(os.environ.get('Q4_LAYER','40')); rank=0
packed=rw.pack_mtp_layer(cp,rank,tp=2,device=dev) if layer==40 else rw.pack_layer(cp,layer,rank,tp=2,device=dev)
hc=packed.hc_mlp
M=int(os.environ.get('Q4_M','3')); seed=int(os.environ.get('Q4_SEED','3'))
torch.manual_seed(1000+layer*100+M*10+seed)
res=(torch.randn(M,8192,device=dev)*0.5).to(torch.bfloat16).contiguous()
attn=(torch.randn(M,2048,device=dev)*0.5).to(torch.bfloat16).contiguous()
inj=(torch.randn(M,4,device=dev)*0.2).to(torch.bfloat16).contiguous()
ro,xn=hc_combine_norm(res,attn,inj,hc.norm,1e-6,4); torch.cuda.synchronize()
ref=torch.nn.functional.linear(xn,hc.w_down); torch.cuda.synchronize()
K=8192; N=272
W=hc.w_down.unsqueeze(0).repeat(M,1,1).contiguous()
lib=ctypes.CDLL('/workspace/q4mono/prod_mono_1225/moe_exact1/libmmac_probe.so')
lib.mmac_chain_probe.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*4+[ctypes.c_void_p]
out=torch.empty((M*(N//16),16,16),dtype=torch.float32,device='cuda')
lib.mmac_chain_probe(xn.data_ptr(),W.data_ptr(),out.data_ptr(),M,K,N,1,torch.cuda.current_stream().cuda_stream)
torch.cuda.synchronize()
res=out[:,0,:].reshape(M,N); res_b=res.to(torch.bfloat16)
neq=(res_b.view(torch.int16)!=ref.view(torch.int16))
print(f'mmac chain vs blas neq={int(neq.sum())}/{neq.numel()}')
if neq.any():
 idx=neq.nonzero()[0]; m,n=int(idx[0]),int(idx[1]); print('first',m,n,'mmac',float(res[m,n]),'blas',float(ref[m,n]),'ulp',int(res_b[m,n].view(torch.int16))-int(ref[m,n].view(torch.int16)))
# sequential fp32 sum in torch via chunking (CPU-ish using torch cumsum? do block patterns)
xf=xn.float(); wf=hc.w_down.float()
print('float sum direct (no bf16 rounding) max diff to blas', float((wf@xf.T).T.sub(ref.float()).abs().max()))
# compare splitk
from vllm.models.qwen4_exp.amd.low_latency_gemm import _load_library
lib2=_load_library(); split=ctypes.c_int(); kper=ctypes.c_int(); lib2.q4_gemv_splitk_plan(K,N,ctypes.byref(split),ctypes.byref(kper))
scr=torch.empty((split.value*16*N,),dtype=torch.float32,device=dev); cnt=torch.zeros(((N+7)//8,),dtype=torch.int32,device=dev)
b=torch.empty((M,N),dtype=torch.bfloat16,device=dev); st=ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
lib2.q4_gemv_bf16_nt_splitk_fused_cg(xn.data_ptr(),hc.w_down.data_ptr(),b.data_ptr(),scr.data_ptr(),cnt.data_ptr(),M,K,N,st); torch.cuda.synchronize()
neq2=(b.view(torch.int16)!=ref.view(torch.int16)); print('splitk vs blas neq',int(neq2.sum()),'first',[(int(i),int(j)) for i,j in neq2.nonzero()[:5]])
neq3=(res_b.view(torch.int16)!=b.view(torch.int16)); print('mmac vs splitk neq',int(neq3.sum()))
cp.close()
