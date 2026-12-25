import sys, torch, ctypes
sys.path.insert(0,'/workspace/q4mono')
import mono_engine as me
from real_weights import Checkpoint, pack_hc
from vllm.models.qwen4_exp.amd.ops import hc as phc
dev=torch.device('cuda:0')
cp=Checkpoint('/workspace/migrated/model_qwen4_exp')
hw=pack_hc(cp,'model.language_model.layers.0.mlp_hyper_connection',dev)
M=2; seed=2104
torch.manual_seed(seed)
hidden=torch.randn(M,8192,device=dev,dtype=torch.bfloat16)
prev=torch.randn(M,2048,device=dev,dtype=torch.bfloat16)
inj=torch.randn(M,4,device=dev,dtype=torch.bfloat16)
ro_ref,xn_ref=phc._hc_combine_norm(hidden,prev,inj,hw.norm,1e-6,4)
ws=me.HCWorkspace(dev,4)
p=me.HP(); me._fill_hp(p,hidden,prev,inj,hw,ws); p.M=M
rc=me.load_libs()['split'].q4_split_hc_launch(ctypes.byref(p),me.stream_ptr()); assert rc==0; torch.cuda.synchronize()
ro_m=ws.ro[:M]
idx=2537; m=idx//8192; s=(idx%8192)//2048; i=idx%2048
print('m,s,i',m,s,i,'res',hidden[m,s*2048+i].item(),'prev',prev[m,i].item(),'inj',inj[m,s].item())
print('prod',ro_ref.flatten()[idx].item(),'mono',ro_m.flatten()[idx].item())
# exact torch formula
rr=hidden.float().view(M,4,2048); ii=2.0*torch.sigmoid(inj.float()/4)
torch_ro=(rr + prev.float()[:,None,:]*ii[:,:,None]).to(torch.bfloat16).view(M,8192)
print('torch',torch_ro.flatten()[idx].item(), 'prod==torch', (ro_ref==torch_ro).all().item())
print('ii torch bits', hex(ii[m,s].view(torch.int32).item()))
# bf16 inj to float
print('inj f32', inj[m,s].float().item(), 'inj/4 f32', (inj[m,s].float()*0.25).item())
