import torch,sys,os
sys.path.insert(0,'/workspace/q4mono')
from real_weights import Checkpoint,pack_hc
from vllm.models.qwen4_exp.amd.ops import hc as phc
from vllm.models.qwen4_exp.amd.ops import hc_fused as hf
from vllm.models.qwen4_exp.amd.ops.q4_decode_dispatcher import switch_enabled
print('enabled hc_mix', switch_enabled('hc_mix'))
print('load', hf._load() is not None, 'fast', hf._load_fast() is not None, hf._FAST_SILU_FN)
dev=torch.device('cuda:0'); cp=Checkpoint('/workspace/migrated/model_qwen4_exp'); hw=pack_hc(cp,'model.language_model.layers.0.mlp_hyper_connection',dev)
def cnt(a,b): return int((a.view(torch.int16)!=b.view(torch.int16)).sum().item())
for M in (1,2,3,4,8):
  tot={'decode_vs_raw':0,'decode_vs_fast':0,'raw_vs_fast':0}; n=0
  for t in range(20):
    torch.manual_seed(100+M*1000+t)
    xn=torch.randn(M,8192,device=dev,dtype=torch.bfloat16)
    # raw silu path production
    d1=hf.hc_decode_fused(xn, hw.w_down, hw.w_up, 4, 256, True)
    # fallback fused silu path
    d2=torch.nn.functional.linear(xn,hw.w_down)
    raw=d2[:,:256].contiguous() if False else d2[:,:256]
    # call fast silu function directly on raw down slice (stride272)
    bi2=hf.hc_up_gate_mix_silu_fast(d2[:,:256], hw.w_up, xn, 4)
    # hc_decode_fused returns (bi, inj); note its path uses internal hc_silu on down
    bi1=d1[0]
    if bi1 is not None and bi2 is not None:
      tot['decode_vs_fast']+=cnt(bi1,bi2)
      lora=phc.hc_silu(d2[:,:256],4)
      bi_old=hf.hc_up_gate_mix_fast(lora, hw.w_up, xn, 4)
      tot['decode_vs_raw']+=cnt(bi1,bi_old)
      tot['raw_vs_fast']+=cnt(bi_old,bi2)
      n+=1
  print('M',M,'n',n,tot)
