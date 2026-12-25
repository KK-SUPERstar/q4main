import sys,torch,numpy as np,torch.nn.functional as F
sys.path.insert(0,'/workspace/q4mono')
from real_weights import Checkpoint,pack_hc
from vllm.models.qwen4_exp.amd.ops import hc as phc
dev=torch.device('cuda:0')
cp=Checkpoint('/workspace/migrated/model_qwen4_exp'); hw=pack_hc(cp,'model.language_model.layers.0.mlp_hyper_connection',dev)
M=2; torch.manual_seed(2105)
hidden=torch.randn(M,8192,device=dev,dtype=torch.bfloat16); prev=torch.randn(M,2048,device=dev,dtype=torch.bfloat16); inj=torch.randn(M,4,device=dev,dtype=torch.bfloat16)
ro,xn=phc._hc_combine_norm(hidden,prev,inj,hw.norm,1e-6,4)
down=F.linear(xn,hw.w_down)  # [M,272] bf16
w=hw.w_down.float().cpu().numpy()
x=xn.float().cpu().numpy()
def bf(v): return v.astype(np.float32)
def to_bf16(v):
    v=np.asarray(v,dtype=np.float32); u=v.view(np.uint32); lsb=(u>>16)&1
    r=((u + 0x7FFF + lsb)>>16).astype(np.uint16)
    return (r.astype(np.uint32)<<16).view(np.float32)
for m in range(M):
    P=x[m][None,:]*w  # [272,8192] fp32 exact products
    ref=down[m].float().cpu().numpy()
    cand={}
    # float64 exact
    cand['f64']=to_bf16(P.astype(np.float64).sum(1).astype(np.float32))
    # sequential fp32
    acc=np.zeros(272,np.float32)
    for k in range(8192): acc=acc+P[:,k]
    cand['seq']=to_bf16(acc)
    # pairwise tree iterative
    t=P.copy()
    while t.shape[1]>1:
        if t.shape[1]%2: t=np.concatenate([t,np.zeros((272,1),np.float32)],axis=1)
        t=t[:,0::2]+t[:,1::2]
    cand['tree']=to_bf16(t[:,0])
    # chunked: within chunk pairwise or seq, across chunks seq
    for C in (4,8,16,32,64,128,256,512):
        q=P.reshape(272,8192//C,C)
        # within chunk sequential
        ci=np.zeros((272,8192//C),np.float32)
        for j in range(C): ci=ci+q[:,:,j]
        # across chunks sequential
        acc=np.zeros(272,np.float32)
        for j in range(8192//C): acc=acc+ci[:,j]
        cand[f'C{C}seq']=to_bf16(acc)
        # within pairwise
        t=q.copy()
        while t.shape[2]>1: t=t[:,:,0::2]+t[:,:,1::2]
        ci=t[:,:,0]
        acc=np.zeros(272,np.float32)
        for j in range(8192//C): acc=acc+ci[:,j]
        cand[f'C{C}pw_outseq']=to_bf16(acc)
        # across chunks pairwise
        t=ci.copy()
        while t.shape[1]>1: t=t[:,0::2]+t[:,1::2]
        cand[f'C{C}pw_pw']=to_bf16(t[:,0])
    print('row',m,'ref0',hex(ref[0].view(np.uint32)),'numsame', {k:int((v.view(np.uint32)==ref.view(np.uint32)).sum()) for k,v in cand.items()})
