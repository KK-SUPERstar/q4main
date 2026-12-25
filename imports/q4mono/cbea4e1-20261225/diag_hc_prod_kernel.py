import sys, torch, ctypes, torch.nn.functional as F, os
sys.path.insert(0,'/workspace/q4mono')
import mono_engine as me
from real_weights import Checkpoint, pack_hc
dev=torch.device('cuda:0')
cp=Checkpoint('/workspace/migrated/model_qwen4_exp')
hw=pack_hc(cp,'model.language_model.layers.0.mlp_hyper_connection',dev)
lib=ctypes.CDLL('/public/home/libaibai2/q4-release-dist/q4-release/q4home/qwen4_vllm/venv310/lib/python3.10/site-packages/vllm/models/qwen4_exp/amd/lib/libq4hcgm_fast.so')
fn=lib.q4_hc_up_gate_mix_strided
fn.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
fn.restype=ctypes.c_int
M=4; HC=4; HID=2048; H=8192; LORA=256
ws=me.HCWorkspace(dev,4)
def cmp(name,a,b):
    d=(a.float()-b.float()).abs(); nz=(d!=0).sum().item()
    print(f"{name}: max={d.max().item():.8g} nz={nz}/{d.numel()}")
    if nz:
        idx=torch.nonzero(d.flatten()!=0).flatten()[0]
        print("  idx",idx.item(),"mono",a.flatten()[idx].item(),"prod",b.flatten()[idx].item())
for trial in range(10):
    torch.manual_seed(trial+100)
    hidden=torch.randn(M,H,device=dev,dtype=torch.bfloat16)
    prev=torch.randn(M,HID,device=dev,dtype=torch.bfloat16)
    inj=torch.randn(M,HC,device=dev,dtype=torch.bfloat16)
    rr=hidden.float().view(M,HC,HID); ii=2.0*torch.sigmoid(inj.float()/HC)
    ro_ref=(rr+prev.float()[:,None,:]*ii[:,:,None]).to(torch.bfloat16).view(M,H)
    x=ro_ref.float().view(M,HC,HID); rrms=torch.rsqrt((x*x).mean(dim=-1,keepdim=True)+1e-6)
    xn_ref=(x*rrms*(1.0+hw.norm.float().view(1,HC,HID))).to(torch.bfloat16).view(M,H)
    down_ref=F.linear(xn_ref, hw.w_down)
    lora_in=down_ref[:,:LORA].float()/HC
    lora_ref=(lora_in*torch.sigmoid(lora_in)).to(torch.bfloat16)
    inj_ref=down_ref[:,LORA:LORA+HC]
    # production fast up/gate mix with strided lora view (simulate stride 272)
    merged=torch.zeros(M,272,device=dev,dtype=torch.bfloat16); merged[:,:256]=lora_ref; merged[:,256:260]=inj_ref
    lora_view=merged[:,:256]
    bi_prod=torch.empty(M,HID,device=dev,dtype=torch.bfloat16)
    rc=fn(ctypes.c_void_p(lora_view.data_ptr()), lora_view.stride(0), ctypes.c_void_p(hw.w_up.data_ptr()), ctypes.c_void_p(xn_ref.data_ptr()), ctypes.c_void_p(bi_prod.data_ptr()), M,256,4,2048, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); assert rc==0
    # mono
    p=me.HP(); me._fill_hp(p,hidden,prev,inj,hw,ws); p.M=M
    rc=me.load_libs()['split'].q4_split_hc_launch(ctypes.byref(p),me.stream_ptr()); assert rc==0; torch.cuda.synchronize()
    print("trial",trial)
    cmp("ro",ws.ro[:M],ro_ref); cmp("xn",ws.xn[:M],xn_ref); cmp("lora",ws.lora[:M],lora_ref); cmp("inj",ws.inj[:M],inj_ref); cmp("bi_vs_prodfast",ws.bi[:M],bi_prod)
