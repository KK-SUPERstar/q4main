import torch,torch.nn.functional as F
M=3; dev=torch.device('cuda:0')
x=torch.randn(M,8192,device=dev,dtype=torch.bfloat16)
w=torch.randn(272,8192,device=dev,dtype=torch.bfloat16)
for _ in range(3): y=F.linear(x,w)
torch.cuda.synchronize()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
    y=F.linear(x,w); torch.cuda.synchronize()
for e in prof.key_averages():
    if e.self_device_time_total>0: print(e.key, e.self_device_time_total)
