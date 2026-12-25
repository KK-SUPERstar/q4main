import sys, ctypes, torch
sys.path.insert(0,'/workspace/q4mono')
from real_weights import Checkpoint, pack_hc
from vllm.models.qwen4_exp.amd.ops import hc as phc
dev=torch.device('cuda:0')
cp=Checkpoint('/workspace/migrated/model_qwen4_exp')
hw=pack_hc(cp,'model.language_model.layers.0.mlp_hyper_connection',dev)
lib=ctypes.CDLL('/workspace/q4mono/dbg_sigvar.so'); lib.dbg_sigvar.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
M=4; H=8192; HD=2048
tot=[0]*6; elems=0
for t in range(20):
    torch.manual_seed(5000+t)
    hidden=torch.randn(M,H,device=dev,dtype=torch.bfloat16)
    prev=torch.randn(M,HD,device=dev,dtype=torch.bfloat16)
    inj=torch.randn(M,4,device=dev,dtype=torch.bfloat16)
    ro_ref,_=phc._hc_combine_norm(hidden,prev,inj,hw.norm,1e-6,4)
    flat=inj.unsqueeze(2).expand(M,4,HD).contiguous().flatten()
    out=torch.empty(6,flat.numel(),device=dev,dtype=torch.float32)
    lib.dbg_sigvar(flat.data_ptr(),out.data_ptr(),flat.numel(),torch.cuda.current_stream().cuda_stream); torch.cuda.synchronize()
    res=hidden.float(); pv=prev.float()[:,None,:].expand(M,4,HD)
    for v in range(6):
        sig=out[v].view(M,4,HD)
        cand=(hidden.float().view(M,4,HD)+pv*sig).to(torch.bfloat16).view(M,H)
        tot[v]+=int((cand!=ro_ref).sum().item())
    elems+=M*H
print('elems',elems,'nz per variant',tot)
