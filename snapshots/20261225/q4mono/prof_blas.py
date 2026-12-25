import torch
M,K,N=3,8192,272
x=torch.randn(M,K,device='cuda',dtype=torch.bfloat16)
w=torch.randn(N,K,device='cuda',dtype=torch.bfloat16)
for _ in range(3): y=torch.nn.functional.linear(x,w)
torch.cuda.synchronize()
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    y=torch.nn.functional.linear(x,w); torch.cuda.synchronize()
print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=15))
