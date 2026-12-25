import ctypes, torch, math
class PP(ctypes.Structure):
    _fields_=[('x',ctypes.c_void_p),('w',ctypes.c_void_p),('qn',ctypes.c_void_p),('kn',ctypes.c_void_p),('pos',ctypes.c_void_p),('slot',ctypes.c_void_p),('tmp',ctypes.c_void_p),('qo',ctypes.c_void_p),('go',ctypes.c_void_p),('kc',ctypes.c_void_p),('vc',ctypes.c_void_p),('sc',ctypes.c_void_p),('sr',ctypes.c_void_p),('M',ctypes.c_int),('np',ctypes.c_int),('ps',ctypes.c_int),('eps',ctypes.c_float),('theta',ctypes.c_float),('rd',ctypes.c_int)]
class IP(ctypes.Structure):
    _fields_=[('x',ctypes.c_void_p),('w',ctypes.c_void_p),('qln',ctypes.c_void_p),('kln',ctypes.c_void_p),('pos',ctypes.c_void_p),('req',ctypes.c_void_p),('seq',ctypes.c_void_p),('qsl',ctypes.c_void_p),('bt',ctypes.c_void_p),('cc',ctypes.c_void_p),('ring',ctypes.c_void_p),('cslot',ctypes.c_void_p),('out',ctypes.c_void_p),('qo',ctypes.c_void_p),('qkt',ctypes.c_void_p),('pool',ctypes.c_void_p),('logits',ctypes.c_void_p),('sk',ctypes.c_void_p),('sc',ctypes.c_void_p),('sr',ctypes.c_void_p),('M',ctypes.c_int),('np',ctypes.c_int),('ps',ctypes.c_int),('ptw',ctypes.c_int),('nreq',ctypes.c_int),('ringn',ctypes.c_int),('cols',ctypes.c_int),('sortn',ctypes.c_int),('eps',ctypes.c_float),('theta',ctypes.c_float)]
class CP(ctypes.Structure):
    _fields_=[('q',ctypes.c_void_p),('k',ctypes.c_void_p),('v',ctypes.c_void_p),('idx',ctypes.c_void_p),('bt',ctypes.c_void_p),('t2r',ctypes.c_void_p),('seq',ctypes.c_void_p),('out',ctypes.c_void_p),('gate',ctypes.c_void_p),('w_o',ctypes.c_void_p),('gated',ctypes.c_void_p),('out_final',ctypes.c_void_p),('part',ctypes.c_void_p),('lse',ctypes.c_void_p),('sc',ctypes.c_void_p),('sr',ctypes.c_void_p),('M',ctypes.c_int),('nh',ctypes.c_int),('qdim',ctypes.c_int),('topk',ctypes.c_int),('np',ctypes.c_int),('ps',ctypes.c_int),('ptw',ctypes.c_int),('nreq',ctypes.c_int),('scale',ctypes.c_float),('sl2',ctypes.c_float)]
LP=ctypes.CDLL('/workspace/build/libq4qsaprepare.so'); LI=ctypes.CDLL('/workspace/build/libq4qsaindex.so'); LC=ctypes.CDLL('/workspace/build/libq4qsacoretail.so')
LP.q4_qsa_prepare_launch.argtypes=[ctypes.c_void_p,ctypes.c_void_p]; LI.q4_qsa_indexer_launch.argtypes=[ctypes.c_void_p,ctypes.c_void_p]; LC.q4_qsa_core_tail_launch.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
torch.manual_seed(55); dev='cuda:0'; M=1; HID=2048; NH=8; KV=1; HD=256; QD=2048; QG=4096; QKVN=4608; IH=128; INH=4; IQK=640; PS=16; PTW_MAIN=512; NP_MAIN=520; PTW_I=128; NP_I=140; COLS=2048; SORTN=2048; OUTW=2051; seq_len=8192; pos=8191
st=lambda: ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
def bf(t): return (torch.randn(*t.shape,device=dev)*t[1]).to(torch.bfloat16).contiguous() if False else (torch.randn(*t.shape,device=dev)*(t[1] if False else 1)).to(torch.bfloat16)
# weights
wqkv=(torch.randn(QKVN,HID,device=dev)*0.02).to(torch.bfloat16).contiguous(); qn=(torch.randn(HD,device=dev)*0.05).to(torch.bfloat16).contiguous(); kn=(torch.randn(HD,device=dev)*0.05).to(torch.bfloat16).contiguous()
wqk=(torch.randn(IQK,HID,device=dev)*0.02).to(torch.bfloat16).contiguous(); iqn=(torch.randn(IH,device=dev)*0.05).to(torch.bfloat16).contiguous(); ikn=(torch.randn(IH,device=dev)*0.05).to(torch.bfloat16).contiguous(); wo=(torch.randn(2048,QD,device=dev)*0.02).to(torch.bfloat16).contiguous()
x=(torch.randn(M,HID,device=dev)*0.5).to(torch.bfloat16).contiguous(); positions=torch.tensor([pos],dtype=torch.int32,device=dev); slots=torch.tensor([pos],dtype=torch.int32,device=dev)
tmp=torch.zeros(M,QKVN,dtype=torch.bfloat16,device=dev); qo=torch.zeros(M,NH,HD,dtype=torch.bfloat16,device=dev); go=torch.zeros(M,NH,HD,dtype=torch.bfloat16,device=dev)
kc=(torch.randn(NP_MAIN,PS,HD,device=dev)*0.5).to(torch.bfloat16).contiguous(); vc=(torch.randn(NP_MAIN,PS,HD,device=dev)*0.5).to(torch.bfloat16).contiguous(); sc=torch.zeros(1,dtype=torch.int32,device=dev); sr=torch.zeros(1,dtype=torch.int32,device=dev)
pp=PP(x.data_ptr(),wqkv.data_ptr(),qn.data_ptr(),kn.data_ptr(),positions.data_ptr(),slots.data_ptr(),tmp.data_ptr(),qo.data_ptr(),go.data_ptr(),kc.data_ptr(),vc.data_ptr(),sc.data_ptr(),sr.data_ptr(),M,NP_MAIN,PS,1e-6,1e7,64)
assert LP.q4_qsa_prepare_launch(ctypes.byref(pp),st())==0; torch.cuda.synchronize()
# indexer
req=torch.zeros(M,dtype=torch.int32,device=dev); seq=torch.tensor([seq_len],dtype=torch.int32,device=dev); qsl=torch.tensor([0,1],dtype=torch.int32,device=dev)
bt_i=(torch.arange(PTW_I,dtype=torch.int32,device=dev)+3)[None,:].contiguous(); cc=(torch.randn(NP_I,PS,IH,device=dev)*0.5).to(torch.bfloat16).contiguous(); ring=torch.zeros(1,8,IH,dtype=torch.bfloat16,device=dev); cslot=torch.tensor([-1],dtype=torch.int32,device=dev)
idx=torch.zeros(M,OUTW,dtype=torch.int32,device=dev); iqo=torch.zeros(M,INH,IH,dtype=torch.bfloat16,device=dev); qkt=torch.zeros(M,IQK,dtype=torch.bfloat16,device=dev); pool=torch.zeros(M,IH,dtype=torch.bfloat16,device=dev); logits=torch.zeros(M,COLS,dtype=torch.float32,device=dev); sk=torch.zeros(M,SORTN,dtype=torch.int64,device=dev)
ip=IP(x.data_ptr(),wqk.data_ptr(),iqn.data_ptr(),ikn.data_ptr(),positions.data_ptr(),req.data_ptr(),seq.data_ptr(),qsl.data_ptr(),bt_i.data_ptr(),cc.data_ptr(),ring.data_ptr(),cslot.data_ptr(),idx.data_ptr(),iqo.data_ptr(),qkt.data_ptr(),pool.data_ptr(),logits.data_ptr(),sk.data_ptr(),sc.data_ptr(),sr.data_ptr(),M,NP_I,PS,PTW_I,1,8,COLS,SORTN,1e-6,1e7)
assert LI.q4_qsa_indexer_launch(ctypes.byref(ip),st())==0; torch.cuda.synchronize()
# core_tail using idx [1,2051]
bt_m=(torch.arange(PTW_MAIN,dtype=torch.int32,device=dev)+3)[None,:].contiguous(); t2r=torch.zeros(M,dtype=torch.int32,device=dev)
attn=torch.zeros(M,NH,HD,dtype=torch.bfloat16,device=dev); gated=torch.zeros(M,QD,dtype=torch.bfloat16,device=dev); outf=torch.zeros(M,2048,dtype=torch.bfloat16,device=dev); part=torch.zeros(M,240,NH,HD,dtype=torch.float32,device=dev); lse=torch.zeros(M,240,NH,dtype=torch.float32,device=dev)
cp=CP(qo.data_ptr(),kc.data_ptr(),vc.data_ptr(),idx.data_ptr(),bt_m.data_ptr(),t2r.data_ptr(),seq.data_ptr(),attn.data_ptr(),go.data_ptr(),wo.data_ptr(),gated.data_ptr(),outf.data_ptr(),part.data_ptr(),lse.data_ptr(),sc.data_ptr(),sr.data_ptr(),M,NH,QD,OUTW,NP_MAIN,PS,PTW_MAIN,1,HD**-0.5,HD**-0.5*1.4426950408889634)
assert LC.q4_qsa_core_tail_launch(ctypes.byref(cp),st())==0; torch.cuda.synchronize()
# reference attention over kernel-selected indices
ids=[int(t) for t in idx[0].cpu().tolist() if 0<=int(t)<seq_len]; ids_t=torch.tensor(ids,device=dev); pages=bt_m[0,(ids_t//PS)].long(); offs=ids_t%PS
kval=kc[pages,offs].float(); vval=vc[pages,offs].float(); qf=qo[0].float()
scv=torch.einsum('hd,td->ht',qf,kval)*HD**-0.5; pr=torch.softmax(scv,dim=-1); ref_attn=torch.einsum('ht,td->hd',pr,vval)
print('full_attn max_abs', (attn[0].float()-ref_attn).abs().max().item(), 'valid_idx',len(ids))
sig=torch.sigmoid(go[0].float()).to(torch.bfloat16); rg=(attn[0].float()*sig.float()).to(torch.bfloat16).reshape(QD); ref_out=(rg.float()@wo.float().T).to(torch.bfloat16)
print('full_out max_abs', (outf[0].float()-ref_out.float()).abs().max().item(), 'exact', (outf[0]==ref_out).float().mean().item())
# timing whole chain 3 launches
for _ in range(5):
    LP.q4_qsa_prepare_launch(ctypes.byref(pp),st()); LI.q4_qsa_indexer_launch(ctypes.byref(ip),st()); LC.q4_qsa_core_tail_launch(ctypes.byref(cp),st())
torch.cuda.synchronize(); e0=torch.cuda.Event(True); e1=torch.cuda.Event(True); e0.record()
for _ in range(30):
    LP.q4_qsa_prepare_launch(ctypes.byref(pp),st()); LI.q4_qsa_indexer_launch(ctypes.byref(ip),st()); LC.q4_qsa_core_tail_launch(ctypes.byref(cp),st())
e1.record(); torch.cuda.synchronize(); print(f'qsa_full_3launch_us={e0.elapsed_time(e1)*1000/30:.2f}')
