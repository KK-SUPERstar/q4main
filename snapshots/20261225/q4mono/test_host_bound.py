import sys, time, torch
sys.path.insert(0,'/workspace/q4mono')
import mono_engine as me
from mono_engine import *
dev=torch.device('cuda:0'); M=3
wa=HCWeights(dev,300); wm=HCWeights(dev,301); gw=GDNWeights(dev,400); mw=MoEWeights(dev,410); qw=QSAWeights(dev,420)
layers=[]
for i in range(40):
    if (i+1)%4==0:
        qws=QSAWorkspace(dev,M,1,16,8,16,8,16,8)
        qws.main_bt[0]=torch.arange(8,dtype=torch.int32,device=dev); qws.idx_bt[0]=torch.arange(8,dtype=torch.int32,device=dev)
        layers.append(QSALayer(dev,M,qw,mw,qws,wa,wm))
    else: layers.append(GDNLayer(dev,M,gw,mw,wa,wm))
torch.manual_seed(306); hidden0=(torch.randn(M,8192,device=dev)*0.5).to(torch.bfloat16).contiguous()
pos=torch.tensor([125,126,127],dtype=torch.int32,device=dev); seq=torch.tensor([128],dtype=torch.int32,device=dev); z=torch.zeros(M,dtype=torch.int32,device=dev); qsl=torch.tensor([0,3],dtype=torch.int32,device=dev); cs=torch.tensor([-1,-1,31],dtype=torch.int32,device=dev)
meta=dict(positions=pos,slots=pos.clone(),comp_slots=cs,seq_lens=seq,token_to_req=z,query_start_loc=qsl)
for _ in range(2): out=run_sequence(layers,hidden0.clone(),**meta)
torch.cuda.synchronize()
e0=torch.cuda.Event(True); e1=torch.cuda.Event(True); e0.record(); t0=time.perf_counter()
for _ in range(5): out=run_sequence(layers,out['hidden'],**meta)
t_host=(time.perf_counter()-t0)*1000/5; e1.record(); torch.cuda.synchronize()
print(f'host_enqueue_ms={t_host:.2f} gpu_event_ms={e0.elapsed_time(e1)/5:.2f}')
