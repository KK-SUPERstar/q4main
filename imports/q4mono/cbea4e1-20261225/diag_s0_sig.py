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
torch.manual_seed(0)
hidden=torch.zeros(M,H,device=dev,dtype=torch.bfloat16)
prev=torch.ones(M,HID,device=dev,dtype=torch.bfloat16)
# wide inj range
inj=(torch.randn(M,HC,device=dev)*8).to(torch.bfloat16)
ro_ref,xn_ref=phc._hc_combine_norm(hidden,prev,inj,hw.norm,1e-6,4)
p=me.HP(); me._fill_hp(p,hidden,prev,inj,hw,ws); p.M=M
rc=me.load_libs()['split'].q4_split_hc_launch(ctypes.byref(p),me.stream_ptr()); assert rc==0; torch.cuda.synchronize()
# mono ro per stream should equal bf16(2*sigmoid(inj_s/4))
mono_s = 2.0*torch.sigmoid(inj.float()*0.25).to(torch.bfloat16)
# compare ref ro stream values
ref0=ro_ref.view(M,HC,HID)[:,:,0]
print("prod_ro_stream0", ref0) 
print("torch_sig", mono_s)
print("mono_ro_stream0", ws.ro[:M].view(M,HC,HID)[:,:,0])
# check prod vs torch sigmoid equality
print("prod_vs_torch equal", (ref0==mono_s).all().item())
print("mono_vs_torch equal", (ws.ro[:M].view(M,HC,HID)[:,:,0]==mono_s).all().item())
print("prod_vs_mono equal", (ref0==ws.ro[:M].view(M,HC,HID)[:,:,0]).all().item())
