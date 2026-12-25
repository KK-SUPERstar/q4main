import torch,sys
sys.path.insert(0,'/workspace/q4mono')
from real_weights import Checkpoint,pack_hc
dev=torch.device('cuda:0'); cp=Checkpoint('/workspace/migrated/model_qwen4_exp'); hw=pack_hc(cp,'model.language_model.layers.0.mlp_hyper_connection',dev)
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
for M in (1,2,3,4,8):
  torch.manual_seed(7+M)
  x=torch.randn(M,8192,device=dev,dtype=torch.bfloat16)
  a=rocm_unquantized_gemm_impl(x,hw.w_down,None)
  b=torch.ops.vllm.rocm_unquantized_gemm(x,hw.w_down,None)
  c=torch.nn.functional.linear(x,hw.w_down)
  print(M, int((a.view(torch.int16)!=b.view(torch.int16)).sum().item()), float((a.float()-c.float()).abs().max().item()), float((b.float()-c.float()).abs().max().item()))
