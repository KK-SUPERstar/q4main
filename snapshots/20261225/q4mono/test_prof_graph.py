import sys, torch, ctypes
sys.path.insert(0,'/workspace/q4mono')
import mono_engine as me
from mono_engine import *
dev=torch.device('cuda:0'); M=3
wa=HCWeights(dev,200); wm=HCWeights(dev,201); gw=GDNWeights(dev,202); mw=MoEWeights(dev,203); qw=QSAWeights(dev,204)
qws=QSAWorkspace(dev,M,1,16,8,16,8,16,8)
qws.main_bt[0]=torch.arange(8,dtype=torch.int32,device=dev); qws.idx_bt[0]=torch.arange(8,dtype=torch.int32,device=dev)
qws.positions.copy_(torch.tensor([125,126,127],dtype=torch.int32,device=dev))
qws.slots.copy_(torch.tensor([125,126,127],dtype=torch.int32,device=dev))
qws.cslot.copy_(torch.tensor([-1,-1,31],dtype=torch.int32,device=dev))
qws.seq.copy_(torch.tensor([128],dtype=torch.int32,device=dev))
qws.req.copy_(torch.zeros(3,dtype=torch.int32,device=dev))
qws.qsl.copy_(torch.tensor([0,3],dtype=torch.int32,device=dev))
torch.manual_seed(205); qws.ring.copy_((torch.randn_like(qws.ring.float())*0.2).to(torch.bfloat16))
torch.manual_seed(206)
hidden=(torch.randn(M,8192,device=dev)*0.5).to(torch.bfloat16).contiguous()
prev_mlp=torch.zeros(M,2048,dtype=torch.bfloat16,device=dev); prev_inj=torch.zeros(M,4,dtype=torch.bfloat16,device=dev)
positions=torch.tensor([125,126,127],dtype=torch.int32,device=dev); slots=positions.clone(); seq_lens=torch.tensor([128],dtype=torch.int32,device=dev)
t2r=torch.zeros(M,dtype=torch.int32,device=dev); qsl=torch.tensor([0,3],dtype=torch.int32,device=dev); comp_slots=torch.tensor([-1,-1,31],dtype=torch.int32,device=dev)
q=QSALayer(dev,M,qw,mw,qws,wa,wm); g=GDNLayer(dev,M,gw,mw,wa,wm)
q.bind_meta(positions,slots,comp_slots,seq_lens,t2r,qsl,copy=False)
st=stream_ptr(); L=load_libs(); ws=qws; w=qw
# prebuild params
ha=HP(); me._fill_hp(ha, hidden, prev_mlp, prev_inj, q.wa, q.hca); ha.M=M
pp=PP(); pp.x=q.hca.bi.data_ptr(); pp.w=w.w_qkv.data_ptr(); pp.qn=w.q_norm.data_ptr(); pp.kn=w.k_norm.data_ptr()
pp.pos=ws.positions.data_ptr(); pp.slot=ws.slots.data_ptr(); pp.tmp=ws.kv_tmp.data_ptr(); pp.qo=ws.qo.data_ptr(); pp.go=ws.go.data_ptr()
pp.kc=ws.kc.data_ptr(); pp.vc=ws.vc.data_ptr(); pp.sc=ws.psc.data_ptr(); pp.sr=ws.psr.data_ptr()
pp.M=M; pp.np=ws.main_pages; pp.ps=ws.page_size; pp.eps=1e-6; pp.theta=1e7; pp.rd=64
ip=IP(); ip.x=q.hca.bi.data_ptr(); ip.w=w.w_qk.data_ptr(); ip.qln=w.qln.data_ptr(); ip.kln=w.kln.data_ptr()
ip.pos=ws.positions.data_ptr(); ip.req=ws.req.data_ptr(); ip.seq=ws.seq.data_ptr(); ip.qsl=ws.qsl.data_ptr(); ip.bt=ws.idx_bt.data_ptr()
ip.cc=ws.cc.data_ptr(); ip.ring=ws.ring.data_ptr(); ip.cslot=ws.cslot.data_ptr(); ip.out=ws.idx.data_ptr()
ip.qo=ws.iqo.data_ptr(); ip.qkt=ws.qkt.data_ptr(); ip.pool=ws.pool.data_ptr(); ip.logits=ws.logits.data_ptr(); ip.sk=ws.sk.data_ptr()
ip.sc=ws.isc.data_ptr(); ip.sr=ws.isr.data_ptr()
ip.M=M; ip.np=ws.idx_pages; ip.ps=ws.page_size; ip.ptw=ws.idx_ptw; ip.nreq=ws.num_req; ip.ringn=ws.ringn; ip.cols=ws.cols; ip.sortn=ws.sortn; ip.eps=1e-6; ip.theta=1e7
cp=CP(); cp.q=ws.qo.data_ptr(); cp.k=ws.kc.data_ptr(); cp.v=ws.vc.data_ptr(); cp.idx=ws.idx.data_ptr()
cp.bt=ws.main_bt.data_ptr(); cp.t2r=ws.req.data_ptr(); cp.seq=ws.seq.data_ptr(); cp.out=ws.attn.data_ptr()
cp.gate=ws.go.data_ptr(); cp.w_o=w.w_o.data_ptr(); cp.gated=ws.gated.data_ptr(); cp.out_final=ws.out.data_ptr()
cp.part=ws.part.data_ptr(); cp.lse=ws.lse.data_ptr(); cp.sc=ws.csc.data_ptr(); cp.sr=ws.csr.data_ptr()
cp.M=M; cp.nh=8; cp.qdim=2048; cp.topk=2051; cp.np=ws.main_pages; cp.ps=ws.page_size; cp.ptw=ws.main_ptw; cp.nreq=ws.num_req
cp.scale=256**-0.5; cp.sl2=256**-0.5*1.4426950408889634
def hc_only(): L['split'].q4_split_hc_launch(ctypes.byref(ha), stream_ptr())
def prep(): L['qsa_prep'].q4_qsa_prepare_launch(ctypes.byref(pp), stream_ptr())
def idx(): L['qsa_idx'].q4_qsa_indexer_launch(ctypes.byref(ip), stream_ptr())
def ct(): L['qsa_ct'].q4_qsa_core_tail_launch(ctypes.byref(cp), stream_ptr())
def gd_mix(): g.mixer(hidden,prev_mlp,prev_inj)
def gd_mlp(): ro,inj,attn=g.mixer(hidden,prev_mlp,prev_inj); g.mlp(ro,attn,inj)
def qs_mix(): q.mixer(hidden,prev_mlp,prev_inj)
def qs_mlp(): ro,inj,attn=q.mixer(hidden,prev_mlp,prev_inj); q.mlp(ro,attn,inj)
def bench_graph(fn,n=40,warm=2):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize()
    e0=torch.cuda.Event(True); e1=torch.cuda.Event(True); e0.record()
    for _ in range(n): g.replay()
    e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1)*1000/n
# populate real idx/cache state before timing standalone kernels
prep(); idx(); torch.cuda.synchronize()
for name,fn in [('hc_only',hc_only),('gdn_mixer',gd_mix),('gdn_layer',gd_mlp),('qsa_prepare',prep),('qsa_indexer',idx),('qsa_coretail',ct),('qsa_mixer',qs_mix),('qsa_layer',qs_mlp)]:
    try: print(name, round(bench_graph(fn),1), flush=True)
    except Exception as e: print(name,'ERR',repr(e), flush=True)
print('idx_valid', [(int((qws.idx[m]>=0).sum()), int(qws.idx[m].min()), int(qws.idx[m].max())) for m in range(M)])
print('sample', qws.idx[2,:20].tolist())
CB=ctypes.CDLL('/workspace/build/libctbench.so')
for m in (0,1,2,4,8,15): getattr(CB,f'run_ct_{m}').argtypes=[ctypes.c_void_p,ctypes.c_void_p]
for m,name in ((0,'ct_full'),(1,'ct_no_attn'),(2,'ct_no_merge'),(4,'ct_no_gate'),(8,'ct_no_oproj'),(15,'ct_empty')):
    print(name, round(bench_graph(lambda m=m: getattr(CB,f'run_ct_{m}')(ctypes.byref(cp), stream_ptr())),1), flush=True)
