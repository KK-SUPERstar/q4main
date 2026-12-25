import ctypes, torch, time
class Params(ctypes.Structure):
    _fields_ = [("x",ctypes.c_void_p),("w_qkvz",ctypes.c_void_p),("w_ba",ctypes.c_void_p),
      ("w_conv",ctypes.c_void_p),("b_conv",ctypes.c_void_p),("A_log",ctypes.c_void_p),("dt_bias",ctypes.c_void_p),
      ("conv_state",ctypes.c_void_p),("ssm_state",ctypes.c_void_p),("conv_cand",ctypes.c_void_p),("ssm_cand",ctypes.c_void_p),("norm_w",ctypes.c_void_p),("w_out",ctypes.c_void_p),
      ("qkvz",ctypes.c_void_p),("ba",ctypes.c_void_p),("conv_out",ctypes.c_void_p),("core_out",ctypes.c_void_p),
      ("norm_out",ctypes.c_void_p),("out_partial",ctypes.c_void_p),("sync_cnt",ctypes.c_void_p),("sync_rel",ctypes.c_void_p),
      ("slot",ctypes.c_int),("ssm_stride",ctypes.c_int),("conv_stride",ctypes.c_int),("eps",ctypes.c_float),("scale",ctypes.c_float),
      ("epoch_base",ctypes.c_int),("state_bf16",ctypes.c_int),("M",ctypes.c_int),("accepted",ctypes.c_int)]
lib = ctypes.CDLL("/public/home/[REDACTED_USER]/q4prep/mono/libq4gdnseg1m.so")
lib.q4gdn_seg1m_launch.argtypes=[ctypes.c_void_p, ctypes.c_void_p]
torch.manual_seed(11); dev=torch.device("cuda:0")
HID,KEY,VAL,HK,HV,D,M=2048,1024,2048,8,16,128,3
QKVZ,QKV,BA=6144,4096,32
bf=lambda t: t.to(torch.bfloat16).contiguous()
x=bf(torch.randn(M,HID)*0.5); wqkv=bf(torch.randn(QKVZ,HID)*0.02); wba=bf(torch.randn(BA,HID)*0.02)
wconv=bf(torch.randn(QKV,4)*0.2); bconv=bf(torch.randn(QKV)*0.1)
Alog=torch.randn(HV)*0.5; dtb=torch.randn(HV)*0.3; nw=bf(torch.randn(D)*0.1+1.0); wout=bf(torch.randn(HID,VAL)*0.02)
slots,slot=3,1
cs0=torch.randn(slots,QKV,3)*0.1; ss0=torch.randn(slots,HV,D,D)*0.05
d=lambda t:t.to(dev).contiguous()
xd,wqd,wbd,wcd,bcd,Ald,dtd,nwd,wod=map(d,[x,wqkv,wba,wconv,bconv,Alog.float(),dtb.float(),nw,wout])
qkvz=torch.zeros(M,QKVZ,dtype=torch.bfloat16,device=dev); ba=torch.zeros(M,BA,dtype=torch.bfloat16,device=dev)
conv_out=torch.zeros(M,QKV,dtype=torch.bfloat16,device=dev); core_out=torch.zeros(M,VAL,dtype=torch.bfloat16,device=dev)
norm_out=torch.zeros(M,VAL,dtype=torch.bfloat16,device=dev); out_part=torch.zeros(M,HID,dtype=torch.bfloat16,device=dev)
sc=torch.zeros(1,dtype=torch.int32,device=dev); sr=torch.zeros(1,dtype=torch.int32,device=dev)
def mk_params(csd,ssd,acc,eb):
    p=Params(); p.x=xd.data_ptr(); p.w_qkvz=wqd.data_ptr(); p.w_ba=wbd.data_ptr(); p.w_conv=wcd.data_ptr(); p.b_conv=bcd.data_ptr()
    p.A_log=Ald.data_ptr(); p.dt_bias=dtd.data_ptr(); p.conv_state=csd.data_ptr(); p.ssm_state=ssd.data_ptr(); p.conv_cand=0; p.ssm_cand=0
    p.norm_w=nwd.data_ptr(); p.w_out=wod.data_ptr(); p.qkvz=qkvz.data_ptr(); p.ba=ba.data_ptr(); p.conv_out=conv_out.data_ptr()
    p.core_out=core_out.data_ptr(); p.norm_out=norm_out.data_ptr(); p.out_partial=out_part.data_ptr()
    p.sync_cnt=sc.data_ptr(); p.sync_rel=sr.data_ptr(); p.slot=slot; p.ssm_stride=HV*D*D; p.conv_stride=QKV*3
    p.eps=1e-5; p.scale=128**-0.5; p.epoch_base=eb; p.state_bf16=0; p.M=M; p.accepted=acc
    return p
EB = 0
def run(acc):
    global EB
    csd=cs0.float().to(dev).contiguous(); ssd=ss0.float().to(dev).contiguous()
    p=mk_params(csd,ssd,acc,EB); EB += 4
    rc=lib.q4gdn_seg1m_launch(ctypes.byref(p), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); torch.cuda.synchronize(); assert rc==0
    return csd,ssd
def ref(acc):
    xf=x.float(); qkvz_r=(wqkv.float()@xf.T).T.to(torch.bfloat16); ba_r=(wba.float()@xf.T).T.to(torch.bfloat16)
    wc=wconv.float(); bc=bconv.float(); cs=cs0[slot].clone(); conv=torch.zeros(M,QKV); s1=cs[:,0].clone(); s2=cs[:,1].clone()
    for t in range(M):
        xq=qkvz_r[t,:QKV].float()
        lin=cs[:,0]*wc[:,0]+cs[:,1]*wc[:,1]+cs[:,2]*wc[:,2]+xq*wc[:,3]+bc
        conv[t]=torch.nn.functional.silu(lin).to(torch.bfloat16)
        cs=torch.stack([cs[:,1],cs[:,2],xq],1)
        if t==acc-1: snap_cs=cs.clone()
    ssm=ss0[slot].clone(); core=torch.zeros(M,HV,D)
    cf=conv.float(); q=cf[:,:KEY].view(M,HK,D); k=cf[:,KEY:2*KEY].view(M,HK,D); v=cf[:,2*KEY:].view(M,HV,D)
    q=q*torch.rsqrt((q*q).sum(-1,keepdim=True)+1e-6)*(D**-0.5); k=k*torch.rsqrt((k*k).sum(-1,keepdim=True)+1e-6)
    bf_=ba_r.float(); bl=bf_[:,:HV]; al=bf_[:,HV:]
    xv=al+dtb.float()[None]; sp=torch.where(xv<=20,torch.log1p(torch.exp(xv)),xv)
    decay=torch.exp(-torch.exp(Alog.float())[None]*sp); beta=torch.sigmoid(bl)
    for t in range(M):
        for h in range(HV):
            kh=h//2; S=ssm[h]*decay[t,h]; kv=S@k[t,kh]; dd=(v[t,h]-kv)*beta[t,h]; S=S+dd[:,None]*k[t,kh][None,:]
            core[t,h]=S@q[t,kh]; ssm[h]=S
        if t==acc-1: snap_ssm=ssm.clone()
    core_b=core.to(torch.bfloat16); z=qkvz_r[:,QKV:].view(M,HV,D).float()
    normed=core_b.float()*torch.rsqrt((core_b.float()**2).mean(-1,keepdim=True)+1e-5)*nw.float()
    norm_r=(normed*torch.nn.functional.silu(z)).to(torch.bfloat16).view(M,VAL)
    out_r=(norm_r.float()@wout.float().T).to(torch.bfloat16)
    return qkvz_r,ba_r,conv,core_b,norm_r,out_r,snap_cs,snap_ssm
def rep(n,a,b):
    a=a.float().cpu(); b=b.float().cpu(); d=(a-b).abs(); print(f"{n:12s} max_abs={d.max().item():.3e} exact={(a==b).float().mean().item():.4f}")
qkvz_r,ba_r,conv_r,core_r,norm_r,out_r,snap_cs,snap_ssm=ref(2)
csd,ssd=run(2)
rep("qkvz",qkvz,qkvz_r); rep("ba",ba,ba_r); rep("conv",conv_out,conv_r); rep("core",core_out.view(M,HV,D),core_r)
rep("norm",norm_out,norm_r); rep("out_part",out_part,out_r); rep("conv_state",csd[slot].cpu(),snap_cs); rep("ssm_state",ssd[slot].cpu(),snap_ssm)
# rollback evidence: state must NOT equal full-3-token advance
_,_,_,_,_,_,snap3_cs,snap3_ssm=ref(3)
d_full=(ssd[slot].cpu()-snap3_ssm).abs().max().item(); print(f"rollback_diff_vs_full3_ssm={d_full:.3e} (must be > 0)")
# accepted=1 & 3 state contracts
for acc in (1,3):
    csd2,ssd2=run(acc)
    _,_,_,_,_,_,sc2,ss2=ref(acc)
    rep(f"acc{acc}_cs",csd2[slot].cpu(),sc2); rep(f"acc{acc}_ssm",ssd2[slot].cpu(),ss2)
# timing M=3
csd=cs0.float().to(dev).contiguous(); ssd=ss0.float().to(dev).contiguous(); n=200
ev0,ev1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True); ev0.record()
for i in range(n):
    p=mk_params(csd,ssd,2,EB+i*4); lib.q4gdn_seg1m_launch(ctypes.byref(p), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
ev1.record(); torch.cuda.synchronize(); print(f"M3_event_avg_us={ev0.elapsed_time(ev1)*1e3/n:.1f}")
EB += n*4  # sync barrier epoch counter after direct timing launches

# ---- deferred MTP candidate snapshot + commit protocol ----
p_commit=Params(); p_commit=lk_params=0
cc=torch.zeros(M,QKV,3,dtype=torch.float32,device=dev); sc_cand=torch.zeros(M,HV,D,D,dtype=torch.float32,device=dev)
cs_live=cs0.float().to(dev).contiguous(); ss_live=ss0.float().to(dev).contiguous()
pc=mk_params(cs_live,ss_live,1,EB); EB+=4
pc.conv_cand=cc.data_ptr(); pc.ssm_cand=sc_cand.data_ptr()
lib.q4gdn_seg1m_commit.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
rc=lib.q4gdn_seg1m_launch(ctypes.byref(pc), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); torch.cuda.synchronize(); assert rc==0
# live state must remain untouched while candidates are pending
assert torch.equal(cs_live[slot].cpu(), cs0[slot].float().cpu())
for accv in (1,2,3):
    cs_live=cs0.float().to(dev).contiguous(); ss_live=ss0.float().to(dev).contiguous()
    pc.conv_state=cs_live.data_ptr(); pc.ssm_state=ss_live.data_ptr()
    rc=lib.q4gdn_seg1m_commit(ctypes.byref(pc),accv,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); torch.cuda.synchronize(); assert rc==0
    rcs,rss=run(accv)
    dc=(cs_live.cpu()-rcs.cpu()).abs().max().item(); ds=(ss_live.cpu()-rss.cpu()).abs().max().item()
    print(f"commit_acc{accv} conv_diff={dc:.3e} ssm_diff={ds:.3e}")
    assert dc < 1e-6 and ds < 1e-5
print("mtp_deferred_commit=OK")
