import sys, ctypes, torch
sys.path.insert(0,'/workspace/q4mono')
from real_weights import Checkpoint, pack_hc
from vllm.models.qwen4_exp.amd.ops import hc as phc
dev=torch.device('cuda:0')
cp=Checkpoint('/workspace/migrated/model_qwen4_exp'); hw=pack_hc(cp,'model.language_model.layers.0.mlp_hyper_connection',dev)
lib=ctypes.CDLL('/workspace/q4mono/dbg_sigvar.so'); lib.dbg_sigvar.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
M=2; torch.manual_seed(2104)
hidden=torch.randn(M,8192,device=dev,dtype=torch.bfloat16); prev=torch.randn(M,2048,device=dev,dtype=torch.bfloat16); inj=torch.randn(M,4,device=dev,dtype=torch.bfloat16)
ro_ref,_=phc._hc_combine_norm(hidden,prev,inj,hw.norm,1e-6,4)
idx=2537; m=0; s=1; i=489
val=inj[m,s].reshape(1).contiguous(); out=torch.empty(6,1,device=dev,dtype=torch.float32)
lib.dbg_sigvar(val.data_ptr(),out.data_ptr(),1,torch.cuda.current_stream().cuda_stream); torch.cuda.synchronize()
for v in range(6):
    sig=out[v,0]
    # torch separate style
    cand=(hidden[m,s*2048+i].float()*0 + hidden[m,s*2048+i].float() + prev[m,i].float()*sig)
    rb=cand.to(torch.bfloat16).item()
    print(v, hex(out[v,0].view(torch.int32).item()&0xffffffff), sig.item(), 'cand',cand.item(),'bf16',rb,'prod',ro_ref.flatten()[idx].item())
# also torch sigmoid
sig=2*torch.sigmoid(inj[m,s].float()*0.25); print('torch',hex(sig.view(torch.int32).item()&0xffffffff),sig.item())
