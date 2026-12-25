import ctypes, torch
class P(ctypes.Structure):
 _fields_=[('q',ctypes.c_void_p),('k',ctypes.c_void_p),('v',ctypes.c_void_p),('idx',ctypes.c_void_p),('bt',ctypes.c_void_p),('t2r',ctypes.c_void_p),('seq',ctypes.c_void_p),('out',ctypes.c_void_p),('gate',ctypes.c_void_p),('w_o',ctypes.c_void_p),('gated',ctypes.c_void_p),('out_final',ctypes.c_void_p),('part',ctypes.c_void_p),('lse',ctypes.c_void_p),('sc',ctypes.c_void_p),('sr',ctypes.c_void_p),('M',ctypes.c_int),('nh',ctypes.c_int),('qdim',ctypes.c_int),('topk',ctypes.c_int),('np',ctypes.c_int),('ps',ctypes.c_int),('ptw',ctypes.c_int),('nreq',ctypes.c_int),('scale',ctypes.c_float),('sl2',ctypes.c_float)]
lib=ctypes.CDLL('/workspace/build/libq4qsacoretail.so'); lib.q4_qsa_core_tail_launch.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
torch.manual_seed(9); dev='cuda:0'; M=3; NH=8; HD=256; QD=NH*HD; TOPK=2048; PS=16; NP=64; PTW=64; NREQ=2
q=(torch.randn(M,NH,HD)*0.5).to(torch.bfloat16).contiguous().to(dev); k=(torch.randn(NP,PS,HD)*0.5).to(torch.bfloat16).contiguous().to(dev); v=(torch.randn(NP,PS,HD)*0.5).to(torch.bfloat16).contiguous().to(dev)
gate=(torch.randn(M,NH,HD)*0.5).to(torch.bfloat16).contiguous().to(dev); w_o=(torch.randn(2048,QD)*0.02).to(torch.bfloat16).contiguous().to(dev)
seq_lens=torch.tensor([180,140],dtype=torch.int32); t2r=torch.tensor([0,0,1],dtype=torch.int32); bt=torch.randint(0,NP,(NREQ,PTW),dtype=torch.int32); idx=torch.randint(-1,200,(M,TOPK),dtype=torch.int32)
btd,seqd,t2rd,idxd=[x.to(dev).contiguous() for x in (bt,seq_lens,t2r,idx)]
out=torch.zeros(M,NH,HD,dtype=torch.bfloat16,device=dev); gated=torch.zeros(M,QD,dtype=torch.bfloat16,device=dev); outf=torch.zeros(M,2048,dtype=torch.bfloat16,device=dev)
part=torch.zeros(M,240,NH,HD,dtype=torch.float32,device=dev); lse=torch.zeros(M,240,NH,dtype=torch.float32,device=dev)
sc=torch.zeros(1,dtype=torch.int32,device=dev); sr=torch.zeros(1,dtype=torch.int32,device=dev)
p=P(); p.q=q.data_ptr(); p.k=k.data_ptr(); p.v=v.data_ptr(); p.idx=idxd.data_ptr(); p.bt=btd.data_ptr(); p.t2r=t2rd.data_ptr(); p.seq=seqd.data_ptr(); p.out=out.data_ptr(); p.gate=gate.data_ptr(); p.w_o=w_o.data_ptr(); p.gated=gated.data_ptr(); p.out_final=outf.data_ptr(); p.part=part.data_ptr(); p.lse=lse.data_ptr(); p.sc=sc.data_ptr(); p.sr=sr.data_ptr(); p.M=M; p.nh=NH; p.qdim=QD; p.topk=TOPK; p.np=NP; p.ps=PS; p.ptw=PTW; p.nreq=NREQ; p.scale=HD**-0.5; p.sl2=HD**-0.5*1.4426950408889634
st=lambda: ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
rc=lib.q4_qsa_core_tail_launch(ctypes.byref(p),st()); torch.cuda.synchronize(); assert rc==0,rc
# fp64 core ref
k64=k.cpu().double(); v64=v.cpu().double(); q64=q.cpu().double(); bt64=bt.long(); core_ref=torch.zeros(M,NH,HD)
for m in range(M):
 req=int(t2r[m]); seq=int(seq_lens[req]); ids=[x for x in idx[m].tolist() if 0<=x<seq]
 if not ids: continue
 ids=torch.tensor(ids); pages=bt64[req,ids//PS]; off=ids%PS; kval=k64[pages,off]; vval=v64[pages,off]
 sc_=(q64[m][None,:,:]*kval[:,None,:]).sum(-1)*(HD**-0.5); pr=torch.softmax(sc_,dim=0); core_ref[m]=torch.einsum('th,td->hd',pr,vval).float()
d=(out.float().cpu()-core_ref).abs(); print(f"core max_abs={d.max().item():.3e} exact={(out.float().cpu()==core_ref).float().mean().item():.3f}")
# tail ref from actual bf16 core output
sig=torch.sigmoid(gate.float()).to(torch.bfloat16); rg=(out.float()*sig.float()).to(torch.bfloat16).view(M,QD); ro=(rg.float()@w_o.float().T).to(torch.bfloat16)
d2=(outf.float().cpu()-ro.float().cpu()).abs(); print(f"tail_out max_abs={d2.max().item():.3e} exact={(outf.float().cpu()==ro.float().cpu()).float().mean().item():.3f}")
e0=torch.cuda.Event(True); e1=torch.cuda.Event(True)
for _ in range(10): lib.q4_qsa_core_tail_launch(ctypes.byref(p),st())
torch.cuda.synchronize(); e0.record()
for _ in range(100): lib.q4_qsa_core_tail_launch(ctypes.byref(p),st())
e1.record(); torch.cuda.synchronize(); print(f"core_tail_us={e0.elapsed_time(e1)*1000/100:.2f}")
