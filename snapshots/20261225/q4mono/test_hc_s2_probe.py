import os,sys,ctypes,torch
sys.path.insert(0,'/workspace/q4mono')
import real_weights as rw
MODEL='/public/home/libaibai2/q4-release-dist/q4-release/q4home/qwen4_vllm/model_qwen4_exp'
dev=torch.device('cuda:0'); layer=int(os.environ.get('Q4_LAYER','40')); rank=int(os.environ.get('Q4_RANK','0')); M=int(os.environ.get('Q4_M','3')); seed=int(os.environ.get('Q4_SEED','3'))
cp=rw.Checkpoint(MODEL)
packed=(rw.pack_mtp_layer(cp,rank,tp=2,device=dev) if layer==40 else rw.pack_layer(cp,layer,rank,tp=2,device=dev)); hc=packed.hc_mlp
torch.manual_seed(1000+layer*100+M*10+seed)
res=(torch.randn(M,8192,device=dev)*0.5).to(torch.bfloat16).contiguous()
attn=(torch.randn(M,2048,device=dev)*0.5).to(torch.bfloat16).contiguous()
inj=(torch.randn(M,4,device=dev)*0.2).to(torch.bfloat16).contiguous()
from vllm.models.qwen4_exp.amd.ops.hc import hc_combine_norm,hc_silu,hc_gate_mix
from vllm.models.qwen4_exp.amd.low_latency_gemm import _load_library
ro,xn=hc_combine_norm(res,attn,inj,hc.norm,1e-6,4)
def splitk(x,w):
    lib=_load_library(); K=w.shape[1]; N=w.shape[0]; MM=x.shape[0]
    sp=ctypes.c_int(); kp=ctypes.c_int(); lib.q4_gemv_splitk_plan(K,N,ctypes.byref(sp),ctypes.byref(kp))
    scr=torch.empty((sp.value*16*N,),dtype=torch.float32,device=x.device); cnt=torch.zeros(((N+7)//8,),dtype=torch.int32,device=x.device)
    out=torch.empty((M,N),dtype=x.dtype,device=x.device); st=ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    rc=lib.q4_gemv_bf16_nt_splitk_fused_cg(x.data_ptr(),w.data_ptr(),out.data_ptr(),scr.data_ptr(),cnt.data_ptr(),MM,K,N,st); assert rc==0
    torch.cuda.synchronize(); return out
down=splitk(xn,hc.w_down); lora_s=hc_silu(down[:,:256],4); torch.cuda.synchronize()
up_ref=splitk(lora_s,hc.w_up); torch.cuda.synchronize()
bi_ref=hc_gate_mix(xn,up_ref,4); torch.cuda.synchronize()
lib=ctypes.CDLL('/workspace/q4mono/prod_mono_1225/hc_up_probe.so')
lib.hc_up_probe_launch.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*3+[ctypes.c_void_p]
lib.hc_gate_probe_launch.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*2+[ctypes.c_int,ctypes.c_void_p]
st=ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
up_p=torch.empty_like(up_ref)
rc=lib.hc_up_probe_launch(lora_s.data_ptr(),hc.w_up.data_ptr(),up_p.data_ptr(),M,256,8192,st); torch.cuda.synchronize(); print('up rc',rc)
neq=(up_p.view(torch.int16)!=up_ref.view(torch.int16)); print('probe up vs base splitk neq',int(neq.sum()),'/',up_p.numel())
if neq.any():
    idx=neq.nonzero()[0]; i,j=int(idx[0]),int(idx[1]); print(' first',i,j,float(up_p[i,j]),float(up_ref[i,j]),int(up_p[i,j].view(torch.int16))-int(up_ref[i,j].view(torch.int16)))
for name,gate in [('ref',up_ref),('probe',up_p)]:
    bi_p=hc_gate_mix(xn,gate,4); torch.cuda.synchronize()
    neq=(bi_p.view(torch.int16)!=bi_ref.view(torch.int16)); print(f'gate_mix({name}) vs base bi neq',int(neq.sum()))
for mode in range(4):
    out=torch.empty(M,2048,dtype=torch.bfloat16,device=dev)
    rc=lib.hc_gate_probe_launch(up_ref.data_ptr(),xn.data_ptr(),out.data_ptr(),M,2048,mode,st); torch.cuda.synchronize()
    neq=(out.view(torch.int16)!=bi_ref.view(torch.int16)); print(f'gate_probe mode={mode} (0=expf*.25,1=expf/4,2=fast*.25,3=fast/4) vs base bi neq',int(neq.sum()))
    if neq.any():
        idx=neq.nonzero()[0]; i,j=int(idx[0]),int(idx[1]); print(' first',i,j,float(out[i,j]),float(bi_ref[i,j]))
cp.close()
