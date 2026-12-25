import ctypes, torch
class Params(ctypes.Structure):
 _fields_=[('q',ctypes.c_void_p),('k',ctypes.c_void_p),('v',ctypes.c_void_p),('idx',ctypes.c_void_p),('bt',ctypes.c_void_p),('t2r',ctypes.c_void_p),('seq',ctypes.c_void_p),('out',ctypes.c_void_p),('part',ctypes.c_void_p),('lse',ctypes.c_void_p),('sc',ctypes.c_void_p),('sr',ctypes.c_void_p),('M',ctypes.c_int),('nh',ctypes.c_int),('topk',ctypes.c_int),('np',ctypes.c_int),('ps',ctypes.c_int),('ptw',ctypes.c_int),('nreq',ctypes.c_int),('scale',ctypes.c_float),('sl2',ctypes.c_float)]
lib=ctypes.CDLL('/workspace/build/libq4qsapersist_nh.so'); lib.q4_qsa_persist_launch.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
torch.manual_seed(7); dev='cuda:0'; M=3; HD=256; TOPK=2048; PS=16; NP=64; PTW=64; NREQ=2
for NH in (8,16):
 q=(torch.randn(M,NH,HD)*0.5).to(torch.bfloat16).contiguous().to(dev); k=(torch.randn(NP,PS,HD)*0.5).to(torch.bfloat16).contiguous().to(dev); v=(torch.randn(NP,PS,HD)*0.5).to(torch.bfloat16).contiguous().to(dev)
 seq_lens=torch.tensor([180,140],dtype=torch.int32); t2r=torch.tensor([0,0,1],dtype=torch.int32)
 bt=torch.randint(0,NP,(NREQ,PTW),dtype=torch.int32); idx=torch.randint(-1,200,(M,TOPK),dtype=torch.int32)
 btd,seqd,t2rd,idxd=[x.to(dev).contiguous() for x in (bt,seq_lens,t2r,idx)]
 out=torch.zeros(M,NH,HD,dtype=torch.bfloat16,device=dev); part=torch.zeros(M,240,NH,HD,dtype=torch.float32,device=dev); lse=torch.zeros(M,240,NH,dtype=torch.float32,device=dev)
 sc=torch.zeros(1,dtype=torch.int32,device=dev); sr=torch.zeros(1,dtype=torch.int32,device=dev)
 p=Params(); p.q=q.data_ptr(); p.k=k.data_ptr(); p.v=v.data_ptr(); p.idx=idxd.data_ptr(); p.bt=btd.data_ptr(); p.t2r=t2rd.data_ptr(); p.seq=seqd.data_ptr(); p.out=out.data_ptr(); p.part=part.data_ptr(); p.lse=lse.data_ptr(); p.sc=sc.data_ptr(); p.sr=sr.data_ptr(); p.M=M; p.nh=NH; p.topk=TOPK; p.np=NP; p.ps=PS; p.ptw=PTW; p.nreq=NREQ; p.scale=HD**-0.5; p.sl2=HD**-0.5*1.4426950408889634
 st=lambda: ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
 rc=lib.q4_qsa_persist_launch(ctypes.byref(p),st()); torch.cuda.synchronize(); assert rc==0,rc
 k64=k.cpu().double(); v64=v.cpu().double(); q64=q.cpu().double(); bt64=bt.long(); out_ref=torch.zeros(M,NH,HD)
 for m in range(M):
  req=int(t2r[m]); seq=int(seq_lens[req]); ids=[x for x in idx[m].tolist() if 0<=x<seq]
  if not ids: continue
  ids=torch.tensor(ids); pages=bt64[req,ids//PS]; off=ids%PS; kval=k64[pages,off]; vval=v64[pages,off]
  sc_=(q64[m][None,:,:]*kval[:,None,:]).sum(-1)*(HD**-0.5); pr=torch.softmax(sc_,dim=0); out_ref[m]=torch.einsum('th,td->hd',pr,vval).float()
 diff=(out.float().cpu()-out_ref).abs(); print(f"NH={NH} max_abs={diff.max().item():.3e} exact={(out.float().cpu()==out_ref).float().mean().item():.3f}",flush=True)
 e0=torch.cuda.Event(True); e1=torch.cuda.Event(True)
 for _ in range(20): lib.q4_qsa_persist_launch(ctypes.byref(p),st())
 torch.cuda.synchronize(); e0.record()
 for _ in range(100): lib.q4_qsa_persist_launch(ctypes.byref(p),st())
 e1.record(); torch.cuda.synchronize(); print(f"NH={NH} us={e0.elapsed_time(e1)*1000/100:.2f}",flush=True)
