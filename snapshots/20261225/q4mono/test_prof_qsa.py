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
def timeit(fn,n=30):
    for _ in range(2): fn()
    torch.cuda.synchronize(); e0=torch.cuda.Event(True); e1=torch.cuda.Event(True); e0.record()
    for _ in range(n): fn()
    e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1)*1000/n
q=QSALayer(dev,M,qw,mw,qws,wa,wm); g=GDNLayer(dev,M,gw,mw,wa,wm)
st=stream_ptr(); L=load_libs(); ws=qws; w=qw
def hc_attn():
    ha=HP(); me._fill_hp(ha, hidden, prev_mlp, prev_inj, q.wa, q.hca); ha.M=M
    L['split'].q4_split_hc_launch(ctypes.byref(ha), st)
print('hc_only_us', round(timeit(hc_attn),1))
def prep():
    pp=PP(); pp.x=q.hca.bi.data_ptr(); pp.w=w.w_qkv.data_ptr(); pp.qn=w.q_norm.data_ptr(); pp.kn=w.k_norm.data_ptr()
    pp.pos=ws.positions.data_ptr(); pp.slot=ws.slots.data_ptr(); pp.tmp=ws.kv_tmp.data_ptr(); pp.qo=ws.qo.data_ptr(); pp.go=ws.go.data_ptr()
    pp.kc=ws.kc.data_ptr(); pp.vc=ws.vc.data_ptr(); pp.sc=ws.psc.data_ptr(); pp.sr=ws.psr.data_ptr()
    pp.M=M; pp.np=ws.main_pages; pp.ps=ws.page_size; pp.eps=1e-6; pp.theta=1e7; pp.rd=64
    L['qsa_prep'].q4_qsa_prepare_launch(ctypes.byref(pp), st)
print('qsa_prepare_us', round(timeit(prep),1))
def idx():
    ip=IP(); ip.x=q.hca.bi.data_ptr(); ip.w=w.w_qk.data_ptr(); ip.qln=w.qln.data_ptr(); ip.kln=w.kln.data_ptr()
    ip.pos=ws.positions.data_ptr(); ip.req=ws.req.data_ptr(); ip.seq=ws.seq.data_ptr(); ip.qsl=ws.qsl.data_ptr(); ip.bt=ws.idx_bt.data_ptr()
    ip.cc=ws.cc.data_ptr(); ip.ring=ws.ring.data_ptr(); ip.cslot=ws.cslot.data_ptr(); ip.out=ws.idx.data_ptr()
    ip.qo=ws.iqo.data_ptr(); ip.qkt=ws.qkt.data_ptr(); ip.pool=ws.pool.data_ptr(); ip.logits=ws.logits.data_ptr(); ip.sk=ws.sk.data_ptr()
    ip.sc=ws.isc.data_ptr(); ip.sr=ws.isr.data_ptr()
    ip.M=M; ip.np=ws.idx_pages; ip.ps=ws.page_size; ip.ptw=ws.idx_ptw; ip.nreq=ws.num_req; ip.ringn=ws.ringn; ip.cols=ws.cols; ip.sortn=ws.sortn; ip.eps=1e-6; ip.theta=1e7
    L['qsa_idx'].q4_qsa_indexer_launch(ctypes.byref(ip), st)
print('qsa_indexer_smallctx_us', round(timeit(idx),1))
def coretail():
    cp=CP(); cp.q=ws.qo.data_ptr(); cp.k=ws.kc.data_ptr(); cp.v=ws.vc.data_ptr(); cp.idx=ws.idx.data_ptr()
    cp.bt=ws.main_bt.data_ptr(); cp.t2r=ws.req.data_ptr(); cp.seq=ws.seq.data_ptr(); cp.out=ws.attn.data_ptr()
    cp.gate=ws.go.data_ptr(); cp.w_o=w.w_o.data_ptr(); cp.gated=ws.gated.data_ptr(); cp.out_final=ws.out.data_ptr()
    cp.part=ws.part.data_ptr(); cp.lse=ws.lse.data_ptr(); cp.sc=ws.csc.data_ptr(); cp.sr=ws.csr.data_ptr()
    cp.M=M; cp.nh=8; cp.qdim=2048; cp.topk=2051; cp.np=ws.main_pages; cp.ps=ws.page_size; cp.ptw=ws.main_ptw; cp.nreq=ws.num_req
    cp.scale=256**-0.5; cp.sl2=256**-0.5*1.4426950408889634
    L['qsa_ct'].q4_qsa_core_tail_launch(ctypes.byref(cp), st)
print('qsa_coretail_smallctx_us', round(timeit(coretail),1))
def moe_only():
    mp=MP(); w2=q.mw; ws2=q.mws; mp.x=q.hcm.bi.data_ptr(); mp.w_router=w2.w_router.data_ptr(); mp.w13=w2.w13.data_ptr(); mp.w2=w2.w2.data_ptr()
    mp.logits=ws2.logits.data_ptr(); mp.eid=ws2.eid.data_ptr(); mp.wt=ws2.wt.data_ptr(); mp.H=ws2.H.data_ptr(); mp.gu=ws2.gu.data_ptr()
    mp.out_partial=ws2.out.data_ptr(); mp.sync_cnt=ws2.sc.data_ptr(); mp.sync_rel=ws2.sr.data_ptr(); mp.mb_tag=ws2.mb.data_ptr()
    mp.M=M; mp.epoch_base=0; mp.w13_s=w2.w13_s.data_ptr(); mp.w2_s=w2.w2_s.data_ptr(); mp.wgate_s=w2.wgate_s.data_ptr()
    mp.Hs=ws2.Hs.data_ptr(); mp.gu_s=ws2.gus.data_ptr(); mp.sg=ws2.sg.data_ptr()
    # full moe launch kernel includes HC_mlp
    pa=HP(); me._fill_hp(pa, g.hca.ro, None, None, g.wa, g.hca); pa.M=M
    hm=HP(); me._fill_hp(hm, g.hca.ro, g.mws.out, g.hca.inj, g.wm, g.hcm); hm.M=M
    lp=LP(); lp.hc_attn=pa; lp.hc_mlp=hm; gp=GP(); gp.M=M; lp.gdn=gp; lp.moe=mp; lp.M=M
    L['split'].q4_split_moe_launch(ctypes.byref(lp), st)
print('moe_split_launch_us', round(timeit(moe_only),1))
