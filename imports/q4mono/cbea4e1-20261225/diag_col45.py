import sys,torch,numpy as np,torch.nn.functional as F
sys.path.insert(0,'/workspace/q4mono')
from real_weights import Checkpoint,pack_hc
from vllm.models.qwen4_exp.amd.ops import hc as phc
dev=torch.device('cuda:0'); M=2; torch.manual_seed(2105)
hidden=torch.randn(M,8192,device=dev,dtype=torch.bfloat16); prev=torch.randn(M,2048,device=dev,dtype=torch.bfloat16); inj=torch.randn(M,4,device=dev,dtype=torch.bfloat16)
cp=Checkpoint('/workspace/migrated/model_qwen4_exp'); hw=pack_hc(cp,'model.language_model.layers.0.mlp_hyper_connection',dev)
ro,xn=phc._hc_combine_norm(hidden,prev,inj,hw.norm,1e-6,4)
down=F.linear(xn,hw.w_down)
x=xn[1].float().cpu().numpy(); w=hw.w_down[45].float().cpu().numpy(); p=(x*w).astype(np.float32)
print('prod bf',hex(np.float32(down[1,45].float().item()).view(np.uint32)))
print('f64',hex(np.float32(np.float64(x).dot(np.float64(w))).view(np.uint32)), np.float64(x).dot(np.float64(w)))
# candidates raw fp32
acc=np.float32(0); [acc:=np.float32(acc+p[k]) for k in range(8192)]
print('seq',hex(acc.view(np.uint32)),acc)
# chunk sizes within seq, across seq
for C in (4,8,16,32,64,128,256,512,1024,2048):
    q=p.reshape(-1,C); ci=np.zeros(q.shape[0],np.float32)
    for j in range(C): ci=np.float32(ci+q[:,j])
    acc=np.float32(0)
    for j in range(len(ci)): acc=np.float32(acc+ci[j])
    # within pairwise, across seq
    t=q.copy()
    while t.shape[1]>1: t=np.float32(t[:,0::2]+t[:,1::2])
    ci2=t[:,0]; acc2=np.float32(0)
    for j in range(len(ci2)): acc2=np.float32(acc2+ci2[j])
    print('C',C,'seq',hex(acc.view(np.uint32)),'pw',hex(acc2.view(np.uint32)))
# blocks of 4 with pairwise tree and sequential accumulation (MFMA K=4 style)
