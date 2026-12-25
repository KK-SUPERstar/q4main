import ctypes, torch, time
class Params(ctypes.Structure):
    _fields_=[("x",ctypes.c_void_p),("w_router",ctypes.c_void_p),("w13",ctypes.c_void_p),("w2",ctypes.c_void_p),
      ("logits",ctypes.c_void_p),("eid",ctypes.c_void_p),("wt",ctypes.c_void_p),("H",ctypes.c_void_p),("gu",ctypes.c_void_p),("out_partial",ctypes.c_void_p),
      ("sync_cnt",ctypes.c_void_p),("sync_rel",ctypes.c_void_p),("mb_tag",ctypes.c_void_p),("M",ctypes.c_int),("epoch_base",ctypes.c_int),
      ("w13_s",ctypes.c_void_p),("w2_s",ctypes.c_void_p),("wgate_s",ctypes.c_void_p),("Hs",ctypes.c_void_p),("gu_s",ctypes.c_void_p),("sg",ctypes.c_void_p)]
lib=ctypes.CDLL("/public/home/[REDACTED_USER]/q4prep/mono/libq4moeseg2.so"); lib.q4moe_seg2_launch.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
torch.manual_seed(5); dev=torch.device("cuda:0"); M=3; HID=2048; E=256; K=8; I=256; GN=512
bf=lambda t:t.to(torch.bfloat16).contiguous()
x=bf(torch.randn(M,HID)*0.5); wr=bf(torch.randn(E,HID)*0.05); w13=bf(torch.randn(E,GN,HID)*0.02); w2=bf(torch.randn(E,HID,I)*0.02)
w13s=bf(torch.randn(GN,HID)*0.02); w2s=bf(torch.randn(HID,I)*0.02); wgs=bf(torch.randn(1,HID)*0.05)
d=lambda t:t.to(dev).contiguous(); xd,wrd,w13d,w2d,ws13,ws2,wgsd=map(d,[x,wr,w13,w2,w13s,w2s,wgs])
logits=torch.zeros(M,E,dtype=torch.float32,device=dev); eid=torch.zeros(M*K,dtype=torch.int32,device=dev); wt=torch.zeros(M*K,dtype=torch.float32,device=dev)
H=torch.zeros(M*K,GN,dtype=torch.bfloat16,device=dev); gu_buf=torch.zeros(M*K,I,dtype=torch.bfloat16,device=dev); out=torch.zeros(M,HID,dtype=torch.bfloat16,device=dev)
sc=torch.zeros(1,dtype=torch.int32,device=dev); sr=torch.zeros(1,dtype=torch.int32,device=dev); mb=torch.zeros(48,dtype=torch.int32,device=dev)
Hs=torch.zeros(M,GN,dtype=torch.bfloat16,device=dev); gus=torch.zeros(M,I,dtype=torch.bfloat16,device=dev); sg=torch.zeros(M,dtype=torch.float32,device=dev)
def mk(eb):
    p=Params(); p.x=xd.data_ptr(); p.w_router=wrd.data_ptr(); p.w13=w13d.data_ptr(); p.w2=w2d.data_ptr()
    p.logits=logits.data_ptr(); p.eid=eid.data_ptr(); p.wt=wt.data_ptr(); p.H=H.data_ptr(); p.gu=gu_buf.data_ptr(); p.out_partial=out.data_ptr()
    p.sync_cnt=sc.data_ptr(); p.sync_rel=sr.data_ptr(); p.mb_tag=mb.data_ptr(); p.M=M; p.epoch_base=eb
    p.w13_s=ws13.data_ptr(); p.w2_s=ws2.data_ptr(); p.wgate_s=wgsd.data_ptr(); p.Hs=Hs.data_ptr(); p.gu_s=gus.data_ptr(); p.sg=sg.data_ptr(); return p
p=mk(0); rc=lib.q4moe_seg2_launch(ctypes.byref(p),ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); torch.cuda.synchronize(); assert rc==0
# reference
lg=(x.float()@wr.float().T); pr=torch.softmax(lg,dim=-1); topv,topi=torch.topk(pr,K,dim=-1)
# tie lower idx: torch.topk order by value; ids should match unless ties (none random)
tw=topv/topv.sum(-1,keepdim=True)
H_ref=torch.zeros(M*K,GN); eid_ref=topi.view(-1)
for m in range(M):
    for j in range(K):
        e=int(topi[m,j]); H_ref[m*K+j]=(x[m].float()@w13[e].float().T).to(torch.bfloat16).float()
out_ref=torch.zeros(M,HID)
for m in range(M):
    for j in range(K):
        e=int(topi[m,j]); h=H_ref[m*K+j]; g=h[:I]; u=h[I:]; gu=(g/(1+torch.exp(-g)))*u; gu=gu.to(torch.bfloat16).float()
        out_ref[m]+=float(tw[m,j])*(gu@w2[e].float().T)
# shared expert contribution (local TP partial)
sgate=torch.sigmoid(x.float()@wgs.float().T)
for m in range(M):
    hs=x[m].float()@w13s.float().T
    g=hs[:I]; u=hs[I:]; gu=(g/(1+torch.exp(-g)))*u; gu=gu.to(torch.bfloat16).float()
    out_ref[m]+=sgate[m,0]*(gu@w2s.float().T)
out_ref=out_ref.to(torch.bfloat16)
def rep(n,a,b):
    a=a.float().cpu(); b=b.float().cpu(); d=(a-b).abs(); print(f"{n:10s} max_abs={d.max().item():.3e} exact={(a==b).float().mean().item():.4f}")
print("sizeof_Params_py=",ctypes.sizeof(Params))
print("ids_match=",bool((eid.view(M,K).cpu().int()==topi.cpu().int()).all()))
rep("wt",wt.view(M,K),tw); rep("logits",logits,lg); rep("H",H.view(M*K,GN),H_ref); rep("out",out,out_ref); rep("Hs",Hs,Hs_ref) if False else None
# timing
n=200; ev0,ev1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True); ev0.record()
for i in range(n):
    p=mk(3+i*3); lib.q4moe_seg2_launch(ctypes.byref(p),ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
ev1.record(); torch.cuda.synchronize(); print(f"M3_moe_seg2_event_avg_us={ev0.elapsed_time(ev1)*1e3/n:.1f}")
