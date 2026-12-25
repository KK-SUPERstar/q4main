import sys, torch, ctypes, torch.nn.functional as F
sys.path.insert(0,'/workspace/q4mono')
import mono_engine as me
from real_weights import Checkpoint, pack_hc
dev=torch.device('cuda:0')
torch.manual_seed(0)
cp=Checkpoint('/workspace/migrated/model_qwen4_exp')
hw=pack_hc(cp,'model.language_model.layers.0.mlp_hyper_connection',dev)
M=4; HC=4; HID=2048; H=8192; LORA=256
hidden=torch.randn(M,H,device=dev,dtype=torch.bfloat16)
prev=torch.randn(M,HID,device=dev,dtype=torch.bfloat16)
inj=torch.randn(M,HC,device=dev,dtype=torch.bfloat16)
# production reference, stepwise (exact Triton formulas)
rr=hidden.float().view(M,HC,HID)
ii=2.0*torch.sigmoid(inj.float()/HC)
ro_ref=(rr+prev.float()[:,None,:]*ii[:,:,None]).to(torch.bfloat16).view(M,H)
x=ro_ref.float().view(M,HC,HID)
rrms=torch.rsqrt((x*x).mean(dim=-1,keepdim=True)+1e-6)
xn_ref=(x*rrms*(1.0+hw.norm.float().view(1,HC,HID))).to(torch.bfloat16).view(M,H)
down_ref=F.linear(xn_ref, hw.w_down)  # production hipBLAS down
lora_in=down_ref[:,:LORA].float()/HC
lora_ref=(lora_in*torch.sigmoid(lora_in)).to(torch.bfloat16)
inj_ref=down_ref[:,LORA:LORA+HC].contiguous()
gate_ref=F.linear(lora_ref, hw.w_up)  # [M,8192]
bi_ref=(torch.sigmoid(gate_ref.float().view(M,HC,HID))*xn_ref.float().view(M,HC,HID)).mean(dim=1).to(torch.bfloat16)
# mono
ws=me.HCWorkspace(dev,4); p=me.HP(); me._fill_hp(p,hidden,prev,inj,hw,ws); p.M=M
rc=me.load_libs()['split'].q4_split_hc_launch(ctypes.byref(p),me.stream_ptr()); assert rc==0; torch.cuda.synchronize()
def stat(name, a, b):
    af=a.float(); bf=b.float(); d=(af-bf).abs()
    nz=(d!=0).sum().item(); bits=(a.view(torch.int16)!=b.view(torch.int16)).sum().item()
    print(f"{name}: max={d.max().item():.8g} nz={nz}/{d.numel()} bitdiff={bits} first={torch.nonzero(d.flatten()!=0).flatten()[:5].tolist()}")
    if nz:
        idx=torch.nonzero(d.flatten()!=0).flatten()[0]
        print("  first vals", af.flatten()[idx].item(), bf.flatten()[idx].item())
for name, mo, ref in [('ro',ws.ro[:M],ro_ref),('xn',ws.xn[:M],xn_ref),('inj',ws.inj[:M],inj_ref),('lora',ws.lora[:M],lora_ref),('bi',ws.bi[:M],bi_ref)]:
    stat(name, mo, ref)
# compare down GEMM rounding: compute down_ref in fp32 exact-ish vs bf16 GEMM
down_fp32=(xn_ref.float() @ hw.w_down.float().T).to(torch.bfloat16)
stat('down_hipblas_vs_fp32cast', down_ref, down_fp32)
