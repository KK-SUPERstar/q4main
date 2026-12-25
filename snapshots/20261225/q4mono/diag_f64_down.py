import sys,torch,numpy as np,torch.nn.functional as F
sys.path.insert(0,'/workspace/q4mono')
from real_weights import Checkpoint,pack_hc
from vllm.models.qwen4_exp.amd.ops import hc as phc
dev=torch.device('cuda:0')
cp=Checkpoint('/workspace/migrated/model_qwen4_exp'); hw=pack_hc(cp,'model.language_model.layers.0.mlp_hyper_connection',dev)
w64=hw.w_down.double(); w32=hw.w_down.float()
tot=0; mism=0; mism32=0; tot32=0
for M in (1,2,3,4):
  for t in range(12):
    seed=100+M*1000+t; torch.manual_seed(seed)
    hidden=torch.randn(M,8192,device=dev,dtype=torch.bfloat16); prev=torch.randn(M,2048,device=dev,dtype=torch.bfloat16); inj=torch.randn(M,4,device=dev,dtype=torch.bfloat16)
    ro,xn=phc._hc_combine_norm(hidden,prev,inj,hw.norm,1e-6,4)
    dref=F.linear(xn,hw.w_down)
    d64=torch.matmul(xn.double(),w64.t()).float().to(torch.bfloat16)
    d32=F.linear(xn.float(),w32).to(torch.bfloat16)
    tot+=dref.numel(); m=(dref!=d64).sum().item(); mism+=m
    tot32+=dref.numel(); mism32+=(dref!=d32).sum().item()
    if m: print('M',M,'seed',seed,'f64 mismatch',m)
print('TOTAL',tot,'f64mismatch',mism,'fp32gemm mismatch',mism32)
