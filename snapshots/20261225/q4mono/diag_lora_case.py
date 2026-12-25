import sys,torch,numpy as np,torch.nn.functional as F
sys.path.insert(0,'/workspace/q4mono')
from real_weights import Checkpoint,pack_hc
from vllm.models.qwen4_exp.amd.ops import hc as phc
dev=torch.device('cuda:0'); M=2; torch.manual_seed(2105)
hidden=torch.randn(M,8192,device=dev,dtype=torch.bfloat16); prev=torch.randn(M,2048,device=dev,dtype=torch.bfloat16); inj=torch.randn(M,4,device=dev,dtype=torch.bfloat16)
cp=Checkpoint('/workspace/migrated/model_qwen4_exp'); hw=pack_hc(cp,'model.language_model.layers.0.mlp_hyper_connection',dev)
ro,xn=phc._hc_combine_norm(hidden,prev,inj,hw.norm,1e-6,4)
down=F.linear(xn,hw.w_down); lora=phc.hc_silu(down[:,:256],4)
print('down row1 col45',down[1,45].item(),hex(np.float32(down[1,45].float().item()).view(np.uint32)))
print('lora row1 col45',lora[1,45].item(),hex(np.float32(lora[1,45].float().item()).view(np.uint32)))
for d in [down[1,45].item()]:
    for x in [d*0.25]:
        # sim our sigmoid via torch float32 exp
        s=1.0/(1.0+np.exp(np.float32(-x)))
        print('numpy silu',np.float32(np.float32(x)*np.float32(s)), 'bf bits',hex(np.float32(np.float32(x)*np.float32(s)).view(np.uint32)))
# print down neighbors around col45
print('downs 40:50',down[1,40:50].float().tolist())
# production hc_silu formula source
import inspect
print(inspect.getsource(phc.hc_silu) if hasattr(phc,'hc_silu') else 'no')
d32=F.linear(xn.float(),hw.w_down.float())
d32b=d32.to(torch.bfloat16)
print('fp32gemm row1 col45 raw',d32[1,45].item(),hex(np.float32(d32[1,45].item()).view(np.uint32)))
print('fp32gemm->bf16',d32b[1,45].item(),hex(np.float32(d32b[1,45].float().item()).view(np.uint32)))
print('down bf16 match count',int((d32b==down).sum().item()), '/',down.numel())
