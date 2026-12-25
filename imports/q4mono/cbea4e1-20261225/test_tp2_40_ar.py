import sys, os, torch, torch.distributed as dist
sys.path.insert(0,'/workspace/q4mono')
import mono_engine as me
from mono_engine import *
rank=int(os.environ['RANK']); world=2
os.environ.setdefault('MASTER_ADDR','127.0.0.1'); os.environ.setdefault('MASTER_PORT','29584')
dist.init_process_group('nccl', rank=rank, world_size=world)
torch.cuda.set_device(rank); dev=torch.device(f'cuda:{rank}'); M=3
wa=HCWeights(dev,300); wm=HCWeights(dev,301)
gw=GDNWeights(dev,400+rank); mw=MoEWeights(dev,410+rank); qw=QSAWeights(dev,420+rank); shared_q=QSAWeights(dev,430)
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
pc=PeerComm(rank)
if rank==0: print('stage peercomm ready',flush=True)
def snap():
    s=[]
    for l in layers:
        if hasattr(l,'gws'): s.append(('g',l.gws.conv_state.clone(),l.gws.ssm_state.clone()))
        else: s.append(('q',l.qws.ring.clone(),l.qws.kc.clone(),l.qws.vc.clone(),l.qws.cc.clone()))
    return s
def restore(s):
    for l,e in zip(layers,s):
        if e[0]=='g': l.gws.conv_state.copy_(e[1]); l.gws.ssm_state.copy_(e[2])
        else: l.qws.ring.copy_(e[1]); l.qws.kc.copy_(e[2]); l.qws.vc.copy_(e[3]); l.qws.cc.copy_(e[4])
torch.manual_seed(306)
hidden0=(torch.randn(M,8192,device=dev)*0.5).to(torch.bfloat16).contiguous()
positions=torch.tensor([125,126,127],dtype=torch.int32,device=dev); slots=positions.clone()
seq_lens=torch.tensor([128],dtype=torch.int32,device=dev); t2r=torch.zeros(M,dtype=torch.int32,device=dev)
qsl=torch.tensor([0,3],dtype=torch.int32,device=dev); comp_slots=torch.tensor([-1,-1,31],dtype=torch.int32,device=dev)
meta=dict(positions=positions,slots=slots,comp_slots=comp_slots,seq_lens=seq_lens,token_to_req=t2r,query_start_loc=qsl)
s0=snap()
if rank==0: print('stage snap',flush=True)
# host RCCL reference one step
out_h=run_sequence(layers,hidden0.clone(),allreduce=lambda t: dist.all_reduce(t,op=dist.ReduceOp.SUM),**meta); torch.cuda.synchronize()
if rank==0: print('stage host run done',flush=True)
h_ref=out_h['hidden'].clone(); m_ref=out_h['prev_mlp'].clone(); i_ref=out_h['prev_inj'].clone()
restore(s0)
if rank==0: print('stage restored',flush=True)
# peer AR one step
out_p=run_sequence(layers,hidden0.clone(),ar=pc,**meta); torch.cuda.synchronize()
if rank==0: print('stage ar run done gen',pc.gen,flush=True)

def gather(t):
    g=[torch.empty_like(t) for _ in range(world)]; dist.all_gather(g,t); return g
gh=gather(out_p['hidden']); gm=gather(out_p['prev_mlp']); gi=gather(out_p['prev_inj'])
gh_ref=gather(h_ref); gm_ref=gather(m_ref); gi_ref=gather(i_ref)
if rank==0:
    print('peer40 finite',bool(torch.isfinite(gh[0].float()).all()),'rank_equal',torch.equal(gh[0],gh[1]),torch.equal(gm[0],gm[1]),torch.equal(gi[0],gi[1]))
    print('peer vs rccl max_abs hidden',float((gh_ref[0].float()-gh[0].float()).abs().max()),'mlp',float((gm_ref[0].float()-gm[0].float()).abs().max()),'inj',float((gi_ref[0].float()-gi[0].float()).abs().max()))
# timing peer mode
for _ in range(2): out_p=run_sequence(layers,out_p['hidden'],ar=pc,**meta)
torch.cuda.synchronize(); dist.barrier(); e0=torch.cuda.Event(True); e1=torch.cuda.Event(True)
e0.record()
for _ in range(5): out_p=run_sequence(layers,out_p['hidden'],ar=pc,**meta)
e1.record(); torch.cuda.synchronize()
if rank==0:
    us=e0.elapsed_time(e1)*1000/5; print(f'tp2_40_peer_ar_us={us:.1f} est_tps={1e6/us:.1f} gen={pc.gen}')
dist.barrier(); dist.destroy_process_group()
