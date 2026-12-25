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
for trial in range(10):
    torch.manual_seed(trial+100)
    hidden=torch.randn(M,H,device=dev,dtype=torch.bfloat16)
    prev=torch.randn(M,HID,device=dev,dtype=torch.bfloat16)
    inj=torch.randn(M,HC,device=dev,dtype=torch.bfloat16)
    ro_ref,xn_ref=phc._hc_combine_norm(hidden,prev,inj,hw.norm,1e-6,4)
    # mono S0+S1+S2
    p=me.HP(); me._fill_hp(p,hidden,prev,inj,hw,ws); p.M=M
    rc=me.load_libs()['split'].q4_split_hc_launch(ctypes.byref(p),me.stream_ptr()); assert rc==0; torch.cuda.synchronize()
    def cmp(name,a,b):
        d=(a.float()-b.float()).abs(); nz=(d!=0).sum().item()
        print(f"  {name}: max={d.max().item():.8g} nz={nz}/{d.numel()}")
    print("trial",trial); cmp("ro",ws.ro[:M],ro_ref); cmp("xn",ws.xn[:M],xn_ref)
