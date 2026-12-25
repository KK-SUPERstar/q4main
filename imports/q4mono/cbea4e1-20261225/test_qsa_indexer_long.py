import ctypes, torch, math
class P(ctypes.Structure):
    _fields_=[('x',ctypes.c_void_p),('w',ctypes.c_void_p),('qln',ctypes.c_void_p),('kln',ctypes.c_void_p),('pos',ctypes.c_void_p),('req',ctypes.c_void_p),('seq',ctypes.c_void_p),('qsl',ctypes.c_void_p),('bt',ctypes.c_void_p),('cc',ctypes.c_void_p),('ring',ctypes.c_void_p),('cslot',ctypes.c_void_p),('out',ctypes.c_void_p),('qo',ctypes.c_void_p),('qkt',ctypes.c_void_p),('pool',ctypes.c_void_p),('logits',ctypes.c_void_p),('sk',ctypes.c_void_p),('sc',ctypes.c_void_p),('sr',ctypes.c_void_p),('M',ctypes.c_int),('np',ctypes.c_int),('ps',ctypes.c_int),('ptw',ctypes.c_int),('nreq',ctypes.c_int),('ringn',ctypes.c_int),('cols',ctypes.c_int),('sortn',ctypes.c_int),('eps',ctypes.c_float),('theta',ctypes.c_float)]
lib=ctypes.CDLL('/workspace/build/libq4qsaindex.so'); lib.q4_qsa_indexer_launch.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
torch.manual_seed(44); dev='cuda:0'; M=1; HID=2048; QG=512; QN=640; HD=128; NH=4; RD=64; RING=8; PS=16; PTW=128; COLS=2048; SORTN=2048; NP=160; OUTW=2051; CR=4
w=(torch.randn(QN,HID)*0.02).to(torch.bfloat16).contiguous().to(dev); qln=(torch.randn(HD)*0.05).to(torch.bfloat16).contiguous().to(dev); kln=(torch.randn(HD)*0.05).to(torch.bfloat16).contiguous().to(dev)
x=(torch.randn(M,HID)*0.5).to(torch.bfloat16).contiguous().to(dev); pos=8191; pos_t=torch.tensor([pos],dtype=torch.int32,device=dev); req_t=torch.zeros(M,dtype=torch.int32,device=dev); seq_t=torch.tensor([8192],dtype=torch.int32,device=dev); qsl_t=torch.tensor([0,1],dtype=torch.int32,device=dev)
bt=(torch.arange(PTW,dtype=torch.int32,device=dev)+3)[None,:].contiguous()
cc=(torch.randn(NP,PS,HD)*0.5).to(torch.bfloat16).contiguous().to(dev); ring=torch.zeros(1,RING,HD,dtype=torch.bfloat16,device=dev); cslot=torch.tensor([-1],dtype=torch.int32,device=dev)
out_t=torch.zeros(M,OUTW,dtype=torch.int32,device=dev); qo=torch.zeros(M,NH,HD,dtype=torch.bfloat16,device=dev); qkt=torch.zeros(M,QN,dtype=torch.bfloat16,device=dev); pool=torch.zeros(M,HD,dtype=torch.bfloat16,device=dev); logits=torch.zeros(M,COLS,dtype=torch.float32,device=dev); sk=torch.zeros(M,SORTN,dtype=torch.int64,device=dev); sc=torch.zeros(1,dtype=torch.int32,device=dev); sr=torch.zeros(1,dtype=torch.int32,device=dev)
pp=P(x.data_ptr(),w.data_ptr(),qln.data_ptr(),kln.data_ptr(),pos_t.data_ptr(),req_t.data_ptr(),seq_t.data_ptr(),qsl_t.data_ptr(),bt.data_ptr(),cc.data_ptr(),ring.data_ptr(),cslot.data_ptr(),out_t.data_ptr(),qo.data_ptr(),qkt.data_ptr(),pool.data_ptr(),logits.data_ptr(),sk.data_ptr(),sc.data_ptr(),sr.data_ptr(),M,NP,PS,PTW,1,RING,COLS,SORTN,1e-6,1e7)
st=lambda: ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
assert lib.q4_qsa_indexer_launch(ctypes.byref(pp),st())==0; torch.cuda.synchronize()
# reference scoring with actual qo and cache
q=qo[0].float(); vals=torch.zeros(2048,device=dev)
for c in range(2048):
    lpg=c//PS; off=c%PS; pageno=int(bt[0,lpg]); kval=cc[pageno,off].float()
    scv=0.0
    for h in range(NH): scv+=torch.clamp((q[h]*kval).sum(),min=0).item()
    vals[c]=scv/math.sqrt(HD)
top=torch.topk(vals,512,largest=True,sorted=True).indices
exp=512*4; ref=torch.full((OUTW,),-1,dtype=torch.int32,device=dev)
for col in range(exp): ref[col]=int(top[col//4])*4+(col%4)
tail_count=(pos+1)-((pos+1)//4)*4
for col in range(exp,OUTW):
    toff=col-exp
    if toff<tail_count and toff<3: ref[col]=((pos+1)//4)*4+toff
a=out_t[0]; mism=(a!=ref).sum().item(); print('long idx_mismatch',mism,'logits_diff',(logits[0]-vals).abs().max().item(),'first',a[:8].tolist(),'ref',ref[:8].tolist(),'last',a[-5:].tolist(),'reflast',ref[-5:].tolist())
e0=torch.cuda.Event(True); e1=torch.cuda.Event(True)
for _ in range(5): lib.q4_qsa_indexer_launch(ctypes.byref(pp),st())
torch.cuda.synchronize(); e0.record()
for _ in range(50): lib.q4_qsa_indexer_launch(ctypes.byref(pp),st())
e1.record(); torch.cuda.synchronize(); print(f'indexer_8192_us={e0.elapsed_time(e1)*1000/50:.2f}')
