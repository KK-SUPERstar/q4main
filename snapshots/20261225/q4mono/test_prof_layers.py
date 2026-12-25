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
prev_mlp=torch.zeros(M,2048,dtype=torch.bfloat16,device=dev)
prev_inj=torch.zeros(M,4,dtype=torch.bfloat16,device=dev)
positions=torch.tensor([125,126,127],dtype=torch.int32,device=dev)
slots=positions.clone(); seq_lens=torch.tensor([128],dtype=torch.int32,device=dev)
t2r=torch.zeros(M,dtype=torch.int32,device=dev); qsl=torch.tensor([0,3],dtype=torch.int32,device=dev)
comp_slots=torch.tensor([-1,-1,31],dtype=torch.int32,device=dev)
meta=dict(positions=positions,slots=slots,comp_slots=comp_slots,seq_lens=seq_lens,token_to_req=t2r,query_start_loc=qsl)
g=GDNLayer(dev,M,gw,mw,wa,wm); q=QSALayer(dev,M,qw,mw,qws,wa,wm)
def timeit(fn,n=30):
    for _ in range(3): fn()
    torch.cuda.synchronize(); e0=torch.cuda.Event(True); e1=torch.cuda.Event(True); e0.record()
    for _ in range(n): fn()
    e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1)*1000/n
# build state dict expected by run_layer? inspect signature by trying
st=dict(hidden=hidden.clone(), prev_mlp=prev_mlp.clone(), prev_inj=prev_inj.clone())
# call layer.mixer/mlp directly to isolate
def gd_mix():
    ro,inj,attn=g.mixer(hidden,prev_mlp,prev_inj); return ro,inj,attn
def gd_mlp():
    ro,inj,attn=g.mixer(hidden,prev_mlp,prev_inj); return g.mlp(ro,attn,inj)
def qs_mix():
    return q.mixer(hidden,prev_mlp,prev_inj,positions,slots,comp_slots,seq_lens,t2r,qsl)
def qs_mlp():
    ro,inj,attn=q.mixer(hidden,prev_mlp,prev_inj,positions,slots,comp_slots,seq_lens,t2r,qsl); return q.mlp(ro,attn,inj)
try:
    print('gdn_mixer_us',round(timeit(gd_mix),1))
    print('gdn_mlp_us',round(timeit(gd_mlp),1))
    print('qsa_mixer_us',round(timeit(qs_mix),1))
    print('qsa_mlp_us',round(timeit(qs_mlp),1))
except Exception as e:
    import traceback; traceback.print_exc()
