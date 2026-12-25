import sys, torch, ctypes
sys.path.insert(0,'/workspace/q4mono')
import mono_engine as me
from mono_engine import *
dev=torch.device('cuda:0'); M=3
wa=HCWeights(dev,200); wm=HCWeights(dev,201); gw=GDNWeights(dev,202); mw=MoEWeights(dev,203); qw=QSAWeights(dev,204)
qws=QSAWorkspace(dev,M,1,16,8,16,8,16,8)
qws.main_bt[0]=torch.arange(8,dtype=torch.int32,device=dev); qws.idx_bt[0]=torch.arange(8,dtype=torch.int32,device=dev)
torch.manual_seed(205); qws.ring.copy_((torch.randn_like(qws.ring.float())*0.2).to(torch.bfloat16))
torch.manual_seed(206)
hidden=(torch.randn(M,8192,device=dev)*0.5).to(torch.bfloat16).contiguous()
prev_mlp=torch.zeros(M,2048,dtype=torch.bfloat16,device=dev); prev_inj=torch.zeros(M,4,dtype=torch.bfloat16,device=dev)
positions=torch.tensor([125,126,127],dtype=torch.int32,device=dev); slots=positions.clone(); seq_lens=torch.tensor([128],dtype=torch.int32,device=dev)
t2r=torch.zeros(M,dtype=torch.int32,device=dev); qsl=torch.tensor([0,3],dtype=torch.int32,device=dev); comp_slots=torch.tensor([-1,-1,31],dtype=torch.int32,device=dev)
q=QSALayer(dev,M,qw,mw,qws,wa,wm); g=GDNLayer(dev,M,gw,mw,wa,wm)
def run():
    ro,inj,attn=g.mixer(hidden,prev_mlp,prev_inj); ro2,inj2,mlp=g.mlp(ro,attn,inj)
    roq,injq,attnq=q.mixer(hidden,prev_mlp,prev_inj,positions,slots,comp_slots,seq_lens,t2r,qsl); roq2,injq2,mlpq=q.mlp(roq,attnq,injq)
for _ in range(3): run()
torch.cuda.synchronize()
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(5): run()
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25))
