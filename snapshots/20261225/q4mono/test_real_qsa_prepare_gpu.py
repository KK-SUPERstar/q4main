"""Real BF16 checkpoint QSA layer3 rank1: prepare kernel vs torch reference."""
import ctypes, torch, sys, time
sys.path.insert(0, '/workspace/q4mono')
import real_weights as rw
class P(ctypes.Structure):
    _fields_=[('x',ctypes.c_void_p),('w',ctypes.c_void_p),('qn',ctypes.c_void_p),('kn',ctypes.c_void_p),('pos',ctypes.c_void_p),('slot',ctypes.c_void_p),('tmp',ctypes.c_void_p),('qo',ctypes.c_void_p),('go',ctypes.c_void_p),('kc',ctypes.c_void_p),('vc',ctypes.c_void_p),('sc',ctypes.c_void_p),('sr',ctypes.c_void_p),('M',ctypes.c_int),('np',ctypes.c_int),('ps',ctypes.c_int),('eps',ctypes.c_float),('theta',ctypes.c_float),('rd',ctypes.c_int)]
lib=ctypes.CDLL('/workspace/build/libq4qsaprepare.so'); lib.q4_qsa_prepare_launch.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
dev='cuda:0'; M=3; HID=2048; NH=8; HD=256; QG=4096; N=4608; NP=64; PS=16; RANK=1
t0=time.time(); cp=rw.Checkpoint('/workspace/migrated/model_qwen4_exp')
a=rw.pack_qsa(cp, 'model.language_model.layers.3.self_attn', RANK, 2, device=dev)
torch.cuda.synchronize(); print(f'loaded QSA layer3 rank{RANK} {time.time()-t0:.1f}s', flush=True)
w=a.w_qkv; qn=a.q_norm; kn=a.k_norm
torch.manual_seed(17)
x=(torch.randn(M,HID,device=dev)*0.5).to(torch.bfloat16).contiguous()
pos=torch.tensor([7,8,9],dtype=torch.int32,device=dev); slot=torch.tensor([17,18,19],dtype=torch.int32,device=dev)
tmp=torch.zeros(M,N,dtype=torch.bfloat16,device=dev); qo=torch.zeros(M,NH,HD,dtype=torch.bfloat16,device=dev); go=torch.zeros(M,NH,HD,dtype=torch.bfloat16,device=dev)
kc=torch.zeros(NP,PS,HD,dtype=torch.bfloat16,device=dev); vc=torch.zeros(NP,PS,HD,dtype=torch.bfloat16,device=dev)
sc=torch.zeros(1,dtype=torch.int32,device=dev); sr=torch.zeros(1,dtype=torch.int32,device=dev)
p=P(x.data_ptr(),w.data_ptr(),qn.data_ptr(),kn.data_ptr(),pos.data_ptr(),slot.data_ptr(),tmp.data_ptr(),qo.data_ptr(),go.data_ptr(),kc.data_ptr(),vc.data_ptr(),sc.data_ptr(),sr.data_ptr(),M,NP,PS,1e-6,1e7,64)
rc=lib.q4_qsa_prepare_launch(ctypes.byref(p),ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); torch.cuda.synchronize(); assert rc==0,rc
qkv=(x.float()@w.float().T).to(torch.bfloat16)
def gemma_rms(a,wt):
    af=a.float(); rr=torch.rsqrt(af.pow(2).mean(-1,keepdim=True)+1e-6); return ((af*rr)*(1+wt.float())).to(torch.bfloat16)
qg=qkv[:,:QG].view(M,NH,512); qraw=qg[...,:HD]; gate_ref=qg[...,HD:]; kraw=qkv[:,QG:QG+HD]; vraw=qkv[:,QG+HD:]
q1=gemma_rms(qraw,qn); k1=gemma_rms(kraw,kn)
theta=1e7; RD=64; freqs=torch.arange(0,RD,2,device=dev).float()/RD; inv=1.0/(theta**freqs); ang=pos.float()[:,None]*inv[None,:]; cos=ang.cos(); sin=ang.sin()
def rope(a):
    x1=a[...,:RD//2].float(); x2=a[...,RD//2:RD].float(); c=cos.reshape(M,*([1]*(a.dim()-2)),RD//2); s=sin.reshape(M,*([1]*(a.dim()-2)),RD//2)
    return torch.cat([x1*c-x2*s, x2*c+x1*s, a[...,RD:].float()],-1).to(torch.bfloat16)
qref=rope(q1); kref=rope(k1).squeeze(1)
def rep(n,a,b):
    aa=a.float().cpu(); bb=b.float().cpu(); d=(aa-bb).abs(); print(f'{n:10s} max_abs={d.max().item():.3e} rms={bb.pow(2).mean().sqrt():.3e} exact={(aa==bb).float().mean().item():.3f}', flush=True); return d.max().item()
mx=max(rep('qkv_tmp',tmp,qkv),rep('q_out',qo,qref),rep('gate_out',go,gate_ref))
for m in range(M):
    sl=int(slot[m]); pg,off=sl//PS,sl%PS
    mx=max(mx,rep(f'k[{m}]',kc[pg,off],kref[m]),rep(f'v[{m}]',vc[pg,off],vraw[m]))
assert mx < 2e-2, mx
print('REAL_QSA_PREPARE_GPU_PASS', flush=True)
