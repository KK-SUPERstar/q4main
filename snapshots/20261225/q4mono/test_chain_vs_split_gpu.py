import ctypes, torch
class HP(ctypes.Structure):
    _fields_=[("residual",ctypes.c_void_p),("prev_block",ctypes.c_void_p),("prev_inj",ctypes.c_void_p),("norm_w",ctypes.c_void_p),("w_down",ctypes.c_void_p),("w_up",ctypes.c_void_p),("residual_out",ctypes.c_void_p),("xn",ctypes.c_void_p),("lora",ctypes.c_void_p),("injection",ctypes.c_void_p),("block_input",ctypes.c_void_p),("sync_cnt",ctypes.c_void_p),("sync_rel",ctypes.c_void_p),("M",ctypes.c_int),("has_prev",ctypes.c_int),("eps",ctypes.c_float),("lora_ld",ctypes.c_int)]
class GP(ctypes.Structure):
    _fields_=[("x",ctypes.c_void_p),("w_qkvz",ctypes.c_void_p),("w_ba",ctypes.c_void_p),("w_conv",ctypes.c_void_p),("b_conv",ctypes.c_void_p),("A_log",ctypes.c_void_p),("dt_bias",ctypes.c_void_p),("conv_state",ctypes.c_void_p),("ssm_state",ctypes.c_void_p),("conv_cand",ctypes.c_void_p),("ssm_cand",ctypes.c_void_p),("norm_w",ctypes.c_void_p),("w_out",ctypes.c_void_p),("qkvz",ctypes.c_void_p),("ba",ctypes.c_void_p),("conv_out",ctypes.c_void_p),("core_out",ctypes.c_void_p),("norm_out",ctypes.c_void_p),("out_partial",ctypes.c_void_p),("sync_cnt",ctypes.c_void_p),("sync_rel",ctypes.c_void_p),("slot",ctypes.c_int),("ssm_stride",ctypes.c_int),("conv_stride",ctypes.c_int),("eps",ctypes.c_float),("scale",ctypes.c_float),("epoch_base",ctypes.c_int),("state_bf16",ctypes.c_int),("M",ctypes.c_int),("accepted",ctypes.c_int),("accepted_dev",ctypes.c_void_p)]
class MP(ctypes.Structure):
    _fields_=[("x",ctypes.c_void_p),("w_router",ctypes.c_void_p),("w13",ctypes.c_void_p),("w2",ctypes.c_void_p),("logits",ctypes.c_void_p),("eid",ctypes.c_void_p),("wt",ctypes.c_void_p),("H",ctypes.c_void_p),("gu",ctypes.c_void_p),("out_partial",ctypes.c_void_p),("sync_cnt",ctypes.c_void_p),("sync_rel",ctypes.c_void_p),("mb_tag",ctypes.c_void_p),("M",ctypes.c_int),("epoch_base",ctypes.c_int),("w13_s",ctypes.c_void_p),("w2_s",ctypes.c_void_p),("wgate_s",ctypes.c_void_p),("Hs",ctypes.c_void_p),("gu_s",ctypes.c_void_p),("sg",ctypes.c_void_p),("w_s_gate",ctypes.c_void_p),("w_s_up",ctypes.c_void_p),("w_s_down",ctypes.c_void_p)]
class LP(ctypes.Structure):
    _fields_=[("hc_attn",HP),("gdn",GP),("hc_mlp",HP),("moe",MP),("M",ctypes.c_int)]
LH=ctypes.CDLL('/workspace/build/libq4hcseg.so'); LG=ctypes.CDLL('/workspace/build/libq4gdnseg1m.so'); LM=ctypes.CDLL('/workspace/build/libq4moeseg2.so'); LL=ctypes.CDLL('/workspace/build/ledger_cur/libq4layersplit_sh.so'); LC=ctypes.CDLL('/workspace/build/ledger_cur/libq4gdnlayer_sh.so'); LC.q4_gdn_layer_launch.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
LS=LL
for fn in (LH.q4_hc_seg_launch,LG.q4gdn_seg1m_launch,LM.q4moe_seg2_launch,LS.q4_split_hc_launch,LS.q4_split_gdn_mixer_launch,LS.q4_split_moe_launch): fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
torch.manual_seed(31); dev=torch.device('cuda:0'); M=3; HID=2048; KEY=1024; VAL=2048; HV=16; D=128; QKVZ=6144; QKV=4096; BA=32
bf=lambda t:t.to(torch.bfloat16).contiguous(); d=lambda t:t.to(dev).contiguous()
# activations & hc weights
res=d(bf(torch.randn(M,8192)*0.5)); pblk=d(bf(torch.randn(M,2048)*0.3)); pinj=d(bf(torch.randn(M,4)*0.3))
def mkhc(nw,wd,wu):
    return (d(bf(nw)),d(bf(wd)),d(bf(wu)))
na,da,ua=mkhc(1+0.1*torch.randn(8192),0.02*torch.randn(272,8192),0.02*torch.randn(8192,256))
nm,dm,um=mkhc(1+0.1*torch.randn(8192),0.02*torch.randn(272,8192),0.02*torch.randn(8192,256))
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
# reference separate
def alloc_hc():
    return [torch.zeros(M,s,dtype=torch.bfloat16,device=dev) for s in (8192,8192,256,4,2048)]
ro_a,xn_a,lo_a,inj_a,bi_a=alloc_hc(); ro_m,xn_m,lo_m,inj_m,bi_m=alloc_hc()
cs1=d(cs0.float()); ss1=d(ss0.float()); gout=torch.zeros(M,HID,dtype=torch.bfloat16,device=dev); mref=torch.zeros(M,HID,dtype=torch.bfloat16,device=dev); mbref=torch.zeros(48,dtype=torch.int32,device=dev)
sc,sr=z(),z()
p_a=hc_struct(res,pblk,pinj,na,da,ua,ro_a,xn_a,lo_a,inj_a,bi_a,sc,sr)
g_ref=gdn_struct(bi_a.data_ptr(),cs1,ss1,gout,sc,sr)
p_m=hc_struct(ro_a,gout,inj_a,nm,dm,um,ro_m,xn_m,lo_m,inj_m,bi_m,sc,sr)
m_ref=moe_struct(bi_m.data_ptr(),mref,sc,sr); m_ref.mb_tag=mbref.data_ptr()
# reference = current single-kernel full chain (same headers as split)
lp_ref=LP(); lp_ref.hc_attn=p_a; lp_ref.gdn=g_ref; lp_ref.hc_mlp=p_m; lp_ref.moe=m_ref; lp_ref.M=M
print('step1..4 full chain ref',flush=True); rc=LC.q4_gdn_layer_launch(ctypes.byref(lp_ref),st()); torch.cuda.synchronize(); print('chain_rc',rc,flush=True); assert rc==0
torch.cuda.synchronize(); eid_ref=eid.clone(); wt_ref=wt.clone(); gout_ref=gout.clone(); sg_ref=sg.clone(); sg_ref=sg.clone()
# combined
ro_a2,xn_a2,lo_a2,inj_a2,bi_a2=[torch.zeros_like(t) for t in (ro_a,xn_a,lo_a,inj_a,bi_a)]
ro_m2,xn_m2,lo_m2,inj_m2,bi_m2=[torch.zeros_like(t) for t in (ro_m,xn_m,lo_m,inj_m,bi_m)]
gout2=torch.zeros_like(gout); m2=torch.zeros_like(mref); eid2=torch.zeros_like(eid); wt2=torch.zeros_like(wt); mb2=torch.zeros_like(mb)
for t in (qkvz,ba,conv_out,core_out,norm_out,logits,eid2,wt2,H,gu,Hs,gus,sg): t.zero_()
cs2=d(cs0.float()); ss2=d(ss0.float()); sc2,sr2=z(),z()
q_a=hc_struct(res,pblk,pinj,na,da,ua,ro_a2,xn_a2,lo_a2,inj_a2,bi_a2,sc2,sr2)
q_g=gdn_struct(bi_a2.data_ptr(),cs2,ss2,gout2,sc2,sr2)
q_m=hc_struct(ro_a2,gout2,inj_a2,nm,dm,um,ro_m2,xn_m2,lo_m2,inj_m2,bi_m2,sc2,sr2)
q_e=moe_struct(bi_m2.data_ptr(),m2,sc2,sr2); q_e.mb_tag=mb2.data_ptr()
lp=LP(); lp.hc_attn=q_a; lp.gdn=q_g; lp.hc_mlp=q_m; lp.moe=q_e; lp.M=M
print('step5 split layer',flush=True);
rc=LS.q4_split_gdn_mixer_launch(ctypes.byref(lp),st()); torch.cuda.synchronize(); print('mixer_rc',rc,flush=True)
# TP2 boundary: allreduce attn partial (identity on single GPU)
rc2=LS.q4_split_moe_launch(ctypes.byref(lp),st()); torch.cuda.synchronize(); print('moe_rc',rc2,flush=True)
def rep(n,a,b):
    aa=a.float().cpu(); bb=b.float().cpu(); dd=(aa-bb).abs(); print(f'{n:12s} max_abs={dd.max().item():.3e} exact={(aa==bb).float().mean().item():.4f}')
rep('bi_attn',bi_a2,bi_a); rep('gdn_out',gout2,gout_ref); rep('bi_mlp',bi_m2,bi_m); rep('moe_out',m2,mref); rep('sg',sg,sg_ref)
rep('resid_attn',ro_a2,ro_a); rep('resid_mlp',ro_m2,ro_m); rep('inj_attn',inj_a2,inj_a); rep('inj_mlp',inj_m2,inj_m)
print('router_ids_match',bool((eid.cpu()==eid_ref.cpu()).all()), 'wt_match',bool((wt.cpu()==wt_ref.cpu()).all()),'sg_exact',bool((sg.cpu()==sg_ref.cpu()).all()))
rep('conv_state',cs1,cs2); rep('ssm_state',ss1,ss2)
n=100; e0=torch.cuda.Event(True); e1=torch.cuda.Event(True)
for _ in range(10): LS.q4_split_gdn_mixer_launch(ctypes.byref(lp),st()); LS.q4_split_moe_launch(ctypes.byref(lp),st())
torch.cuda.synchronize(); e0.record()
for _ in range(n): LS.q4_split_gdn_mixer_launch(ctypes.byref(lp),st()); LS.q4_split_moe_launch(ctypes.byref(lp),st())
e1.record(); torch.cuda.synchronize(); print(f'split_mixer_plus_moe_us={e0.elapsed_time(e1)*1e3/n:.1f}')
