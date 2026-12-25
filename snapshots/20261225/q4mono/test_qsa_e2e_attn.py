import ctypes, torch
class PP(ctypes.Structure):
    _fields_=[('x',ctypes.c_void_p),('w',ctypes.c_void_p),('qn',ctypes.c_void_p),('kn',ctypes.c_void_p),('pos',ctypes.c_void_p),('slot',ctypes.c_void_p),('tmp',ctypes.c_void_p),('qo',ctypes.c_void_p),('go',ctypes.c_void_p),('kc',ctypes.c_void_p),('vc',ctypes.c_void_p),('sc',ctypes.c_void_p),('sr',ctypes.c_void_p),('M',ctypes.c_int),('np',ctypes.c_int),('ps',ctypes.c_int),('eps',ctypes.c_float),('theta',ctypes.c_float),('rd',ctypes.c_int)]
class CP(ctypes.Structure):
    _fields_=[('q',ctypes.c_void_p),('k',ctypes.c_void_p),('v',ctypes.c_void_p),('idx',ctypes.c_void_p),('bt',ctypes.c_void_p),('t2r',ctypes.c_void_p),('seq',ctypes.c_void_p),('out',ctypes.c_void_p),('gate',ctypes.c_void_p),('w_o',ctypes.c_void_p),('gated',ctypes.c_void_p),('out_final',ctypes.c_void_p),('part',ctypes.c_void_p),('lse',ctypes.c_void_p),('sc',ctypes.c_void_p),('sr',ctypes.c_void_p),('M',ctypes.c_int),('nh',ctypes.c_int),('qdim',ctypes.c_int),('topk',ctypes.c_int),('np',ctypes.c_int),('ps',ctypes.c_int),('ptw',ctypes.c_int),('nreq',ctypes.c_int),('scale',ctypes.c_float),('sl2',ctypes.c_float)]
LP=ctypes.CDLL('/workspace/build/libq4qsaprepare.so'); LC=ctypes.CDLL('/workspace/build/libq4qsacoretail.so')
LP.q4_qsa_prepare_launch.argtypes=[ctypes.c_void_p,ctypes.c_void_p]; LC.q4_qsa_core_tail_launch.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
torch.manual_seed(21); dev='cuda:0'; M=3; HID=2048; NH=8; HD=256; QD=NH*HD; QG=4096; N=4608; NP=64; PS=16; PTW=64; NREQ=1; TOPK=128
x=(torch.randn(M,HID)*0.5).to(torch.bfloat16).contiguous().to(dev); w=(torch.randn(N,HID)*0.02).to(torch.bfloat16).contiguous().to(dev)
qn=(torch.randn(HD)*0.05).to(torch.bfloat16).contiguous().to(dev); kn=(torch.randn(HD)*0.05).to(torch.bfloat16).contiguous().to(dev)
pos=torch.tensor([7,8,9],dtype=torch.int32,device=dev); slot=torch.tensor([7,8,9],dtype=torch.int32,device=dev)
tmp=torch.zeros(M,N,dtype=torch.bfloat16,device=dev); qo=torch.zeros(M,NH,HD,dtype=torch.bfloat16,device=dev); go=torch.zeros(M,NH,HD,dtype=torch.bfloat16,device=dev)
kc=(torch.randn(NP,PS,HD)*0.5).to(torch.bfloat16).contiguous().to(dev); vc=(torch.randn(NP,PS,HD)*0.5).to(torch.bfloat16).contiguous().to(dev)
sc=torch.zeros(1,dtype=torch.int32,device=dev); sr=torch.zeros(1,dtype=torch.int32,device=dev)
pp=PP(x.data_ptr(),w.data_ptr(),qn.data_ptr(),kn.data_ptr(),pos.data_ptr(),slot.data_ptr(),tmp.data_ptr(),qo.data_ptr(),go.data_ptr(),kc.data_ptr(),vc.data_ptr(),sc.data_ptr(),sr.data_ptr(),M,NP,PS,1e-6,1e7,64)
st=lambda: ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
assert LP.q4_qsa_prepare_launch(ctypes.byref(pp),st())==0; torch.cuda.synchronize()
w_o=(torch.randn(2048,QD)*0.02).to(torch.bfloat16).contiguous().to(dev)
bt=torch.tensor([[0,1,2,3,4,5,6,7]],dtype=torch.int32,device=dev); t2r=torch.tensor([0,0,0],dtype=torch.int32,device=dev); seq=torch.tensor([13],dtype=torch.int32,device=dev)
idx=torch.randint(-1,13,(M,TOPK),dtype=torch.int32,device=dev)
attn=torch.zeros(M,NH,HD,dtype=torch.bfloat16,device=dev); gated=torch.zeros(M,QD,dtype=torch.bfloat16,device=dev); outf=torch.zeros(M,2048,dtype=torch.bfloat16,device=dev)
part=torch.zeros(M,240,NH,HD,dtype=torch.float32,device=dev); lse=torch.zeros(M,240,NH,dtype=torch.float32,device=dev)
cp=CP(qo.data_ptr(),kc.data_ptr(),vc.data_ptr(),idx.data_ptr(),bt.data_ptr(),t2r.data_ptr(),seq.data_ptr(),attn.data_ptr(),go.data_ptr(),w_o.data_ptr(),gated.data_ptr(),outf.data_ptr(),part.data_ptr(),lse.data_ptr(),sc.data_ptr(),sr.data_ptr(),M,NH,QD,TOPK,NP,PS,PTW,NREQ,HD**-0.5,HD**-0.5*1.4426950408889634)
assert LC.q4_qsa_core_tail_launch(ctypes.byref(cp),st())==0; torch.cuda.synchronize()
# reference using actual prepared q/gate/cache
k64=kc.cpu().double(); v64=vc.cpu().double(); q64=qo.cpu().double(); core_ref=torch.zeros(M,NH,HD)
for m in range(M):
    ids=[t for t in idx[m].cpu().tolist() if 0<=t<13]
    if not ids: continue
    ids=torch.tensor(ids); bt64=bt.cpu().long(); pages=bt64[0,ids//PS]; off=ids%PS
    kval=k64[pages,off]; vval=v64[pages,off]
    s=(q64[m][None,:,:]*kval[:,None,:]).sum(-1)*(HD**-0.5); pr=torch.softmax(s,dim=0); core_ref[m]=torch.einsum('th,td->hd',pr,vval).float()
d=(attn.float().cpu()-core_ref).abs(); print(f'e2e_core max_abs={d.max().item():.3e}')
sig=torch.sigmoid(go.float()).to(torch.bfloat16); rg=(attn.float()*sig.float()).to(torch.bfloat16).view(M,QD); ref_out=(rg.float()@w_o.float().T).to(torch.bfloat16)
d2=(outf.float().cpu()-ref_out.float().cpu()).abs(); print(f'e2e_out max_abs={d2.max().item():.3e} exact={(outf.float().cpu()==ref_out.float().cpu()).float().mean().item():.4f}')
