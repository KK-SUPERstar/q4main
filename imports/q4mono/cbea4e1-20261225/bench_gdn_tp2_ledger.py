import ctypes, torch, os, torch.distributed as dist
class HP(ctypes.Structure):
    _fields_=[("residual",ctypes.c_void_p),("prev_block",ctypes.c_void_p),("prev_inj",ctypes.c_void_p),("norm_w",ctypes.c_void_p),("w_down",ctypes.c_void_p),("w_up",ctypes.c_void_p),("residual_out",ctypes.c_void_p),("xn",ctypes.c_void_p),("lora",ctypes.c_void_p),("injection",ctypes.c_void_p),("block_input",ctypes.c_void_p),("sync_cnt",ctypes.c_void_p),("sync_rel",ctypes.c_void_p),("M",ctypes.c_int),("has_prev",ctypes.c_int),("eps",ctypes.c_float),("lora_ld",ctypes.c_int)]
class GP(ctypes.Structure):
    _fields_=[("x",ctypes.c_void_p),("w_qkvz",ctypes.c_void_p),("w_ba",ctypes.c_void_p),("w_conv",ctypes.c_void_p),("b_conv",ctypes.c_void_p),("A_log",ctypes.c_void_p),("dt_bias",ctypes.c_void_p),("conv_state",ctypes.c_void_p),("ssm_state",ctypes.c_void_p),("conv_cand",ctypes.c_void_p),("ssm_cand",ctypes.c_void_p),("norm_w",ctypes.c_void_p),("w_out",ctypes.c_void_p),("qkvz",ctypes.c_void_p),("ba",ctypes.c_void_p),("conv_out",ctypes.c_void_p),("core_out",ctypes.c_void_p),("norm_out",ctypes.c_void_p),("out_partial",ctypes.c_void_p),("sync_cnt",ctypes.c_void_p),("sync_rel",ctypes.c_void_p),("slot",ctypes.c_int),("ssm_stride",ctypes.c_int),("conv_stride",ctypes.c_int),("eps",ctypes.c_float),("scale",ctypes.c_float),("epoch_base",ctypes.c_int),("state_bf16",ctypes.c_int),("M",ctypes.c_int),("accepted",ctypes.c_int),("accepted_dev",ctypes.c_void_p)]
class MP(ctypes.Structure):
    _fields_=[("x",ctypes.c_void_p),("w_router",ctypes.c_void_p),("w13",ctypes.c_void_p),("w2",ctypes.c_void_p),("logits",ctypes.c_void_p),("eid",ctypes.c_void_p),("wt",ctypes.c_void_p),("H",ctypes.c_void_p),("gu",ctypes.c_void_p),("out_partial",ctypes.c_void_p),("sync_cnt",ctypes.c_void_p),("sync_rel",ctypes.c_void_p),("mb_tag",ctypes.c_void_p),("M",ctypes.c_int),("epoch_base",ctypes.c_int),("w13_s",ctypes.c_void_p),("w2_s",ctypes.c_void_p),("wgate_s",ctypes.c_void_p),("Hs",ctypes.c_void_p),("gu_s",ctypes.c_void_p),("sg",ctypes.c_void_p),("w_s_gate",ctypes.c_void_p),("w_s_up",ctypes.c_void_p),("w_s_down",ctypes.c_void_p)]
class LP(ctypes.Structure):
    _fields_=[("hc_attn",HP),("gdn",GP),("hc_mlp",HP),("moe",MP),("M",ctypes.c_int)]
LH=ctypes.CDLL('/workspace/build/libq4hcseg.so'); LG=ctypes.CDLL('/workspace/build/libq4gdnseg1m.so'); LM=ctypes.CDLL('/workspace/build/libq4moeseg2.so'); LL=ctypes.CDLL('/workspace/build/ledger_cur/libq4layersplit_sh.so')
LS=LL
for fn in (LH.q4_hc_seg_launch,LG.q4gdn_seg1m_launch,LM.q4moe_seg2_launch,LS.q4_split_hc_launch,LS.q4_split_gdn_mixer_launch,LS.q4_split_moe_launch): fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
rank=int(os.environ['RANK']); world=2
os.environ.setdefault('MASTER_ADDR','127.0.0.1'); os.environ.setdefault('MASTER_PORT','29579')
dist.init_process_group('nccl', rank=rank, world_size=world)
torch.cuda.set_device(rank); dev=torch.device(f'cuda:{rank}'); M=3; HID=2048; KEY=1024; VAL=2048; HV=16; D=128; QKVZ=6144; QKV=4096; BA=32
bf=lambda t:t.to(torch.bfloat16).contiguous(); d=lambda t:t.to(dev).contiguous()
torch.manual_seed(100)
# activations & hc weights
res=d(bf(torch.randn(M,8192)*0.5)); pblk=d(bf(torch.randn(M,2048)*0.3)); pinj=d(bf(torch.randn(M,4)*0.3))
def mkhc(nw,wd,wu):
    return (d(bf(nw)),d(bf(wd)),d(bf(wu)))
na,da,ua=mkhc(1+0.1*torch.randn(8192),0.02*torch.randn(272,8192),0.02*torch.randn(8192,256))
nm,dm,um=mkhc(1+0.1*torch.randn(8192),0.02*torch.randn(272,8192),0.02*torch.randn(8192,256))
torch.manual_seed(200+rank)
# gdn
x=bf(torch.randn(M,HID)*0.5); wqkv=bf(torch.randn(QKVZ,HID)*0.02); wba=bf(torch.randn(BA,HID)*0.02); wconv=bf(torch.randn(QKV,4)*0.2); bconv=bf(torch.randn(QKV)*0.1)
Alog=torch.randn(HV)*0.5; dtb=torch.randn(HV)*0.3; gnw=bf(torch.randn(D)*0.1+1); wout=bf(torch.randn(HID,VAL)*0.02)
slots,slot=3,1; cs0=torch.randn(slots,QKV,3)*0.1; ss0=torch.randn(slots,HV,D,D)*0.05
wqd,wbd,wcd,bcd,Ald,dtd,gnwd,wod=map(d,[wqkv,wba,wconv,bconv,Alog.float(),dtb.float(),gnw,wout])
# moe
E,K,I,GN=256,8,256,512; wr=d(bf(torch.randn(E,HID)*0.05)); w13=d(bf(torch.randn(E,GN,HID)*0.02)); w2=d(bf(torch.randn(E,HID,I)*0.02)); w13s=d(bf(torch.randn(GN,HID)*0.02)); w2s=d(bf(torch.randn(HID,I)*0.02)); wgs=d(bf(torch.randn(1,HID)*0.05))
logits=torch.zeros(M,E,dtype=torch.float32,device=dev); eid=torch.zeros(M*K,dtype=torch.int32,device=dev); wt=torch.zeros(M*K,dtype=torch.float32,device=dev)
H=torch.zeros(M*K,GN,dtype=torch.bfloat16,device=dev); gu=torch.zeros(M*K,I,dtype=torch.bfloat16,device=dev); mout=torch.zeros(M,HID,dtype=torch.bfloat16,device=dev)
Hs=torch.zeros(M,GN,dtype=torch.bfloat16,device=dev); gus=torch.zeros(M,I,dtype=torch.bfloat16,device=dev); sg=torch.zeros(M,dtype=torch.float32,device=dev); mb=torch.zeros(48,dtype=torch.int32,device=dev)
def z(): return torch.zeros(1,dtype=torch.int32,device=dev)
st=lambda: ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
def hc_struct(res_t,pb,pi,nw,wd,wu,ro,xn,lo,inj,bi,sc,sr,has_prev=True):
    p=HP(); p.residual=res_t.data_ptr(); p.prev_block=pb.data_ptr() if has_prev else 0; p.prev_inj=pi.data_ptr() if has_prev else 0
    p.norm_w=nw.data_ptr(); p.w_down=wd.data_ptr(); p.w_up=wu.data_ptr(); p.residual_out=ro.data_ptr(); p.xn=xn.data_ptr(); p.lora=lo.data_ptr(); p.injection=inj.data_ptr(); p.block_input=bi.data_ptr(); p.sync_cnt=sc.data_ptr(); p.sync_rel=sr.data_ptr(); p.M=M; p.has_prev=1 if has_prev else 0; p.eps=1e-5; return p
def gdn_struct(xptr,cs,ss,gout,sc,sr):
    p=GP(); p.x=xptr; p.w_qkvz=wqd.data_ptr(); p.w_ba=wbd.data_ptr(); p.w_conv=wcd.data_ptr(); p.b_conv=bcd.data_ptr(); p.A_log=Ald.data_ptr(); p.dt_bias=dtd.data_ptr(); p.conv_state=cs.data_ptr(); p.ssm_state=ss.data_ptr(); p.norm_w=gnwd.data_ptr(); p.w_out=wod.data_ptr()
    p.qkvz=qkvz.data_ptr(); p.ba=ba.data_ptr(); p.conv_out=conv_out.data_ptr(); p.core_out=core_out.data_ptr(); p.norm_out=norm_out.data_ptr(); p.out_partial=gout.data_ptr(); p.sync_cnt=sc.data_ptr(); p.sync_rel=sr.data_ptr(); p.slot=slot; p.ssm_stride=HV*D*D; p.conv_stride=QKV*3; p.eps=1e-5; p.scale=128**-0.5; p.state_bf16=0; p.M=M; p.accepted=M; return p
def moe_struct(xptr,out,sc,sr):
    p=MP(); p.x=xptr; p.w_router=wr.data_ptr(); p.w13=w13.data_ptr(); p.w2=w2.data_ptr(); p.logits=logits.data_ptr(); p.eid=eid.data_ptr(); p.wt=wt.data_ptr(); p.H=H.data_ptr(); p.gu=gu.data_ptr(); p.out_partial=out.data_ptr(); p.sync_cnt=sc.data_ptr(); p.sync_rel=sr.data_ptr(); p.mb_tag=mb.data_ptr(); p.M=M; p.w13_s=w13s.data_ptr(); p.w2_s=w2s.data_ptr(); p.wgate_s=wgs.data_ptr(); p.Hs=Hs.data_ptr(); p.gu_s=gus.data_ptr(); p.sg=sg.data_ptr(); return p
qkvz=torch.zeros(M,QKVZ,dtype=torch.bfloat16,device=dev); ba=torch.zeros(M,BA,dtype=torch.bfloat16,device=dev); conv_out=torch.zeros(M,QKV,dtype=torch.bfloat16,device=dev); core_out=torch.zeros(M,VAL,dtype=torch.bfloat16,device=dev); norm_out=torch.zeros(M,VAL,dtype=torch.bfloat16,device=dev)

# --- TP2 split execution with real RCCL allreduce boundaries ---
def alloc_hc():
    return [torch.zeros(M,s,dtype=torch.bfloat16,device=dev) for s in (8192,8192,256,4,2048)]
ro_a,xn_a,lo_a,inj_a,bi_a=alloc_hc(); ro_m,xn_m,lo_m,inj_m,bi_m=alloc_hc()
cs2=d(cs0.float()); ss2=d(ss0.float()); gout2=torch.zeros(M,HID,dtype=torch.bfloat16,device=dev); m2=torch.zeros(M,HID,dtype=torch.bfloat16,device=dev)
mb2=torch.zeros(48,dtype=torch.int32,device=dev); sc2,sr2=z(),z()
for t in (qkvz,ba,conv_out,core_out,norm_out,logits,eid,wt,H,gu,Hs,gus,sg): t.zero_()
q_a=hc_struct(res,pblk,pinj,na,da,ua,ro_a,xn_a,lo_a,inj_a,bi_a,sc2,sr2)
q_g=gdn_struct(bi_a.data_ptr(),cs2,ss2,gout2,sc2,sr2)
q_m=hc_struct(ro_a,gout2,inj_a,nm,dm,um,ro_m,xn_m,lo_m,inj_m,bi_m,sc2,sr2)
q_e=moe_struct(bi_m.data_ptr(),m2,sc2,sr2); q_e.mb_tag=mb2.data_ptr()
lp=LP(); lp.hc_attn=q_a; lp.gdn=q_g; lp.hc_mlp=q_m; lp.moe=q_e; lp.M=M
def run_path(do_ar):
    # reset state/buffers for a clean pass
    cs_t=d(cs0.float()); ss_t=d(ss0.float()); sc_t,sr_t=z(),z()
    ro_a_t,xn_a_t,lo_a_t,inj_a_t,bi_a_t=alloc_hc(); ro_m_t,xn_m_t,lo_m_t,inj_m_t,bi_m_t=alloc_hc()
    go_t=torch.zeros_like(gout2); mo_t=torch.zeros_like(m2); mb_t=torch.zeros_like(mb2)
    for t in (qkvz,ba,conv_out,core_out,norm_out,logits,eid,wt,H,gu,Hs,gus,sg): t.zero_()
    pa=hc_struct(res,pblk,pinj,na,da,ua,ro_a_t,xn_a_t,lo_a_t,inj_a_t,bi_a_t,sc_t,sr_t)
    pg=gdn_struct(bi_a_t.data_ptr(),cs_t,ss_t,go_t,sc_t,sr_t)
    pm=hc_struct(ro_a_t,go_t,inj_a_t,nm,dm,um,ro_m_t,xn_m_t,lo_m_t,inj_m_t,bi_m_t,sc_t,sr_t)
    pe=moe_struct(bi_m_t.data_ptr(),mo_t,sc_t,sr_t); pe.mb_tag=mb_t.data_ptr()
    lpt=LP(); lpt.hc_attn=pa; lpt.gdn=pg; lpt.hc_mlp=pm; lpt.moe=pe; lpt.M=M
    assert LS.q4_split_gdn_mixer_launch(ctypes.byref(lpt),st())==0; torch.cuda.synchronize()
    local_attn=go_t.clone()
    if do_ar: dist.all_reduce(go_t, op=dist.ReduceOp.SUM); torch.cuda.synchronize()
    assert LS.q4_split_moe_launch(ctypes.byref(lpt),st())==0; torch.cuda.synchronize()
    local_mlp=mo_t.clone()
    if do_ar: dist.all_reduce(mo_t, op=dist.ReduceOp.SUM); torch.cuda.synchronize()
    return local_attn, go_t.clone(), local_mlp, mo_t.clone(), ro_m_t.clone(), inj_m_t.clone(), ro_a_t.clone(), inj_a_t.clone()
la0,attn_r,lm0,mlp_r,ro_r,inj_r,roa_r,inja_r=run_path(True)
# exchange metadata
def gather(t):
    g=[torch.empty_like(t) for _ in range(world)]; dist.all_gather(g,t); return g
ga=gather(la0); gm=gather(mlp_r); gro=gather(ro_r); ginj=gather(inj_r); gra=gather(roa_r); gj=gather(inja_r)
sum_attn_ref=(ga[0].float()+ga[1].float()).to(torch.bfloat16)
if rank==0:
    print('attn_reduced_vs_sum max_abs', (attn_r.float()-sum_attn_ref.float()).abs().max().item(), 'exact', (attn_r==sum_attn_ref).float().mean().item())
    print('rank_equal mlp', torch.equal(gm[0],gm[1]), 'ro', torch.equal(gro[0],gro[1]), 'inj', torch.equal(ginj[0],ginj[1]), 'roa', torch.equal(gra[0],gra[1]), 'inja', torch.equal(gj[0],gj[1]))
# no-allreduce divergence
la_na,attn_na,lm_na,mlp_na,_,_,_,_=run_path(False)
gna=gather(mlp_na); gattn=gather(attn_na)
if rank==0:
    print('no_ar rank0_vs_rank1 attn_equal', torch.equal(gattn[0],gattn[1]), 'mlp_equal', torch.equal(gna[0],gna[1]))
# timing breakdown (kernel-only / kernel+RCCL / full layer)
def timeit(fn, n=40, warm=5):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); dist.barrier()
    e0=torch.cuda.Event(True); e1=torch.cuda.Event(True); e0.record()
    for _ in range(n): fn()
    e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1)*1000.0/n
def f_mix_k(): LS.q4_split_gdn_mixer_launch(ctypes.byref(lp),st())
def f_mix_ar(): LS.q4_split_gdn_mixer_launch(ctypes.byref(lp),st()); dist.all_reduce(gout2,op=dist.ReduceOp.SUM)
def f_mlp_k(): LS.q4_split_moe_launch(ctypes.byref(lp),st())
def f_mlp_ar(): LS.q4_split_moe_launch(ctypes.byref(lp),st()); dist.all_reduce(m2,op=dist.ReduceOp.SUM)
def f_full():
    LS.q4_split_gdn_mixer_launch(ctypes.byref(lp),st()); dist.all_reduce(gout2,op=dist.ReduceOp.SUM)
    LS.q4_split_moe_launch(ctypes.byref(lp),st()); dist.all_reduce(m2,op=dist.ReduceOp.SUM)
ts={}
for name,fn in [('mixer_kernel',f_mix_k),('mixer_plus_ar',f_mix_ar),('mlp_kernel',f_mlp_k),('mlp_plus_ar',f_mlp_ar),('full_layer',f_full)]:
    ts[name]=timeit(fn)
if rank==0:
    print('TIMING_US', {k:round(v,1) for k,v in ts.items()})
    print('AR_DERIVED_US', {'mixer_ar':round(ts['mixer_plus_ar']-ts['mixer_kernel'],1),'mlp_ar':round(ts['mlp_plus_ar']-ts['mlp_kernel'],1),'two_ar':round(ts['full_layer']-ts['mixer_kernel']-ts['mlp_kernel'],1)})
dist.barrier(); dist.destroy_process_group()
