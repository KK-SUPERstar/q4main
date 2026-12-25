import sys, os, torch, torch.distributed as dist
sys.path.insert(0,'/workspace/q4mono')
import mono_engine as me
from mono_engine import *
rank=int(os.environ['RANK']); world=2
os.environ.setdefault('MASTER_ADDR','127.0.0.1'); os.environ.setdefault('MASTER_PORT','29583')
dist.init_process_group('nccl', rank=rank, world_size=world)
torch.cuda.set_device(rank); dev=torch.device(f'cuda:{rank}'); M=3
wa=HCWeights(dev,300); wm=HCWeights(dev,301)
gw=GDNWeights(dev,400+rank); mw=MoEWeights(dev,410+rank); qw=QSAWeights(dev,420+rank)
shared_q=QSAWeights(dev,430)
for a in ('q_norm','k_norm','w_qk','qln','kln'): setattr(qw,a,getattr(shared_q,a))
layers=[]
for i in range(40):
    if (i+1)%4==0:
        qws=QSAWorkspace(dev,M,1,16,8,16,8,16,8)
        qws.main_bt[0]=torch.arange(8,dtype=torch.int32,device=dev); qws.idx_bt[0]=torch.arange(8,dtype=torch.int32,device=dev)
        torch.manual_seed(500+i); qws.ring.copy_((torch.randn_like(qws.ring.float())*0.2).to(torch.bfloat16))
        layers.append(QSALayer(dev,M,qw,mw,qws,wa,wm))
    else:
        layers.append(GDNLayer(dev,M,gw,mw,wa,wm))
torch.manual_seed(306)
hidden=(torch.randn(M,8192,device=dev)*0.5).to(torch.bfloat16).contiguous()
positions=torch.tensor([125,126,127],dtype=torch.int32,device=dev); slots=positions.clone()
seq_lens=torch.tensor([128],dtype=torch.int32,device=dev); t2r=torch.zeros(M,dtype=torch.int32,device=dev)
qsl=torch.tensor([0,3],dtype=torch.int32,device=dev); comp_slots=torch.tensor([-1,-1,31],dtype=torch.int32,device=dev)
meta=dict(positions=positions,slots=slots,comp_slots=comp_slots,seq_lens=seq_lens,token_to_req=t2r,query_start_loc=qsl)
ar=lambda t: dist.all_reduce(t, op=dist.ReduceOp.SUM)
out=run_sequence(layers,hidden,allreduce=ar,**meta); torch.cuda.synchronize()
def gather(t):
    g=[torch.empty_like(t) for _ in range(world)]; dist.all_gather(g,t); return g
gh=gather(out['hidden']); gm=gather(out['prev_mlp']); gi=gather(out['prev_inj'])
if rank==0:
    print('tp2_40 finite',bool(torch.isfinite(gh[0].float()).all()),'rank_equal hidden',torch.equal(gh[0],gh[1]),'mlp',torch.equal(gm[0],gm[1]),'inj',torch.equal(gi[0],gi[1]))
    print('hidden_mean',gh[0].float().mean().item(),'mlp_mean',gm[0].float().mean().item())
for _ in range(2): out=run_sequence(layers,out['hidden'],allreduce=ar,**meta)
torch.cuda.synchronize(); dist.barrier(); e0=torch.cuda.Event(True); e1=torch.cuda.Event(True)
e0.record()
for _ in range(5): out=run_sequence(layers,out['hidden'],allreduce=ar,**meta)
e1.record(); torch.cuda.synchronize()
if rank==0:
    us=e0.elapsed_time(e1)*1000/5; print(f'tp2_40_with_rccl_us={us:.1f} est_tps={1e6/us:.1f}')
dist.barrier(); dist.destroy_process_group()
