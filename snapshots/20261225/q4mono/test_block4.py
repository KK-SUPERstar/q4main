import sys, torch, time
sys.path.insert(0,'/workspace/q4mono')
import mono_engine as me
from mono_engine import *
dev=torch.device('cuda:0'); M=3
# shared weights (structural block test; avoids 4x MoE memory)
wa=HCWeights(dev,200); wm=HCWeights(dev,201); gw=GDNWeights(dev,202); mw=MoEWeights(dev,203); qw=QSAWeights(dev,204)
qws=QSAWorkspace(dev,M,1,16,8,16,8,16,8)
qws.main_bt[0]=torch.arange(8,dtype=torch.int32,device=dev)
qws.idx_bt[0]=torch.arange(8,dtype=torch.int32,device=dev)
# ring/random caches
torch.manual_seed(205); qws.ring.copy_((torch.randn_like(qws.ring.float())*0.2).to(torch.bfloat16))
layers=[GDNLayer(dev,M,gw,mw,wa,wm) for _ in range(3)] + [QSALayer(dev,M,qw,mw,qws,wa,wm)]
torch.manual_seed(206)
hidden=(torch.randn(M,8192,device=dev)*0.5).to(torch.bfloat16).contiguous()
positions=torch.tensor([125,126,127],dtype=torch.int32,device=dev)
slots=positions.clone()
seq_lens=torch.tensor([128],dtype=torch.int32,device=dev)
t2r=torch.zeros(M,dtype=torch.int32,device=dev)
qsl=torch.tensor([0,3],dtype=torch.int32,device=dev)
comp_slots=torch.tensor([-1,-1,31],dtype=torch.int32,device=dev)
meta=dict(positions=positions,slots=slots,comp_slots=comp_slots,seq_lens=seq_lens,token_to_req=t2r,query_start_loc=qsl)
st=None
out=run_sequence(layers,hidden,allreduce=None,**meta)
torch.cuda.synchronize()
print('block4 hidden',tuple(out['hidden'].shape),'finite',bool(torch.isfinite(out['hidden'].float()).all()),'mlp_finite',bool(torch.isfinite(out['prev_mlp'].float()).all()),'inj_finite',bool(torch.isfinite(out['prev_inj'].float()).all()))
print('hidden_mean',out['hidden'].float().mean().item(),'mlp_mean',out['prev_mlp'].float().mean().item(),'inj_mean',out['prev_inj'].float().mean().item())
print('qsa main kc slot127 nonzero',bool(qws.kc[7,15].abs().sum().item()>0),'cc group31 nonzero',bool(qws.cc[1,15].abs().sum().item()>0))
# timing 4-layer block (state continues updating)
for _ in range(3): out=run_sequence(layers,out['hidden'],allreduce=None,**meta)
torch.cuda.synchronize(); e0=torch.cuda.Event(True); e1=torch.cuda.Event(True); e0.record()
for _ in range(10): out=run_sequence(layers,out['hidden'],allreduce=None,**meta)
e1.record(); torch.cuda.synchronize(); print(f'block4_us={e0.elapsed_time(e1)*1000/10:.1f}')
