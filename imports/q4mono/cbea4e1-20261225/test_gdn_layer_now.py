import sys,time,torch
sys.path.insert(0,'/workspace/q4mono')
from mono_engine import *
dev=torch.device('cuda:0'); M=3
print(torch.cuda.get_device_properties(0), flush=True)
wa=HCWeights(dev,200); wm=HCWeights(dev,201); gw=GDNWeights(dev,202); mw=MoEWeights(dev,203)
g=GDNLayer(dev,M,gw,mw,wa,wm)
hidden=(torch.randn(M,8192,device=dev)*0.5).to(torch.bfloat16).contiguous()
prev_mlp=torch.zeros(M,2048,dtype=torch.bfloat16,device=dev); prev_inj=torch.zeros(M,4,dtype=torch.bfloat16,device=dev)
print('calling mixer',flush=True); r=g.mixer(hidden,prev_mlp,prev_inj); torch.cuda.synchronize(); print('mixer ok',flush=True)
r2=g.mlp(r[0],r[2],r[1]); torch.cuda.synchronize(); print('mlp ok',flush=True)
