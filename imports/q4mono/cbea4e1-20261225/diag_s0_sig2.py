import sys, torch, ctypes
sys.path.insert(0,'/workspace/q4mono')
import mono_engine as me
from real_weights import Checkpoint, pack_hc
from vllm.models.qwen4_exp.amd.ops import hc as phc
dev=torch.device('cuda:0')
cp=Checkpoint('/workspace/migrated/model_qwen4_exp')
hw=pack_hc(cp,'model.language_model.layers.0.mlp_hyper_connection',dev)
M=4; HC=4; HID=2048; H=8192
ws=me.HCWorkspace(dev,4)
tot=0
for t in range(20):
    torch.manual_seed(t)
    hidden=torch.zeros(M,H,device=dev,dtype=torch.bfloat16)
    prev=torch.ones(M,HID,device=dev,dtype=torch.bfloat16)
    inj=(torch.randn(M,HC,device=dev)*6).to(torch.bfloat16)
    p=me.HP(); me._fill_hp(p,hidden,prev,inj,hw,ws); p.M=M
    rc=me.load_libs()['split'].q4_split_hc_launch(ctypes.byref(p),me.stream_ptr()); assert rc==0; torch.cuda.synchronize()
    mono=ws.ro[:M].view(M,HC,HID)[:,:,0].float()
    torch_bf=(2.0*torch.sigmoid(inj.float()*0.25)).to(torch.bfloat16).float()
    nz=(mono!=torch_bf).sum().item(); tot+=nz
    if nz: print("trial",t,"nz",nz, mono[mono!=torch_bf][:3].tolist(), torch_bf[mono!=torch_bf][:3].tolist())
print("TOTAL",tot)
