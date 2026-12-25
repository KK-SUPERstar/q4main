import sys, os, torch, torch.distributed as dist
sys.path.insert(0,'/workspace/q4mono')
import mono_engine as me
from mono_engine import *
rank=int(os.environ['RANK']); world=2
os.environ.setdefault('MASTER_ADDR','127.0.0.1'); os.environ.setdefault('MASTER_PORT','29581')
dist.init_process_group('nccl', rank=rank, world_size=world)
torch.cuda.set_device(rank); dev=torch.device(f'cuda:{rank}'); M=3
# replicated weights (same across TP ranks)
wa=HCWeights(dev,300); wm=HCWeights(dev,301)
# sharded/noised GDN/MoE weights differ by rank
gw=GDNWeights(dev,400+rank); mw=MoEWeights(dev,410+rank); qw=QSAWeights(dev,420+rank)
# replicated QSA norm/indexer weights same on both ranks
shared_q=QSAWeights(dev,430)
for a in ('q_norm','k_norm','w_qk','qln','kln'):
    setattr(qw,a,getattr(shared_q,a))
qws=QSAWorkspace(dev,M,1,16,8,16,8,16,8)
qws.main_bt[0]=torch.arange(8,dtype=torch.int32,device=dev)
qws.idx_bt[0]=torch.arange(8,dtype=torch.int32,device=dev)
torch.manual_seed(305); qws.ring.copy_((torch.randn_like(qws.ring.float())*0.2).to(torch.bfloat16))
layers=[GDNLayer(dev,M,gw,mw,wa,wm) for _ in range(3)] + [QSALayer(dev,M,qw,mw,qws,wa,wm)]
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
    print('tp2_block4 finite',bool(torch.isfinite(gh[0].float()).all()))
    print('rank_equal hidden',torch.equal(gh[0],gh[1]),'mlp',torch.equal(gm[0],gm[1]),'inj',torch.equal(gi[0],gi[1]))
    print('hidden_mean',gh[0].float().mean().item(),'mlp_mean',gm[0].float().mean().item())
# timing
for _ in range(3): out=run_sequence(layers,out['hidden'],allreduce=ar,**meta)
torch.cuda.synchronize(); dist.barrier(); e0=torch.cuda.Event(True); e1=torch.cuda.Event(True)
e0.record()
for _ in range(10): out=run_sequence(layers,out['hidden'],allreduce=ar,**meta)
e1.record(); torch.cuda.synchronize()
if rank==0: print(f'tp2_block4_with_rccl_us={e0.elapsed_time(e1)*1000/10:.1f}')
dist.barrier(); dist.destroy_process_group()
