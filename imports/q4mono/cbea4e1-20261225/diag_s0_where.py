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
for trial in [0,6,7,1]:
    torch.manual_seed(trial+100)
    hidden=torch.randn(M,H,device=dev,dtype=torch.bfloat16)
    prev=torch.randn(M,HID,device=dev,dtype=torch.bfloat16)
    inj=torch.randn(M,HC,device=dev,dtype=torch.bfloat16)
    ro_ref,xn_ref=phc._hc_combine_norm(hidden,prev,inj,hw.norm,1e-6,4)
    p=me.HP(); me._fill_hp(p,hidden,prev,inj,hw,ws); p.M=M
    rc=me.load_libs()['split'].q4_split_hc_launch(ctypes.byref(p),me.stream_ptr()); assert rc==0; torch.cuda.synchronize()
    ro_mono=ws.ro[:M].clone()
    # torch formulas
    rr=hidden.float().view(M,HC,HID); ii=2.0*torch.sigmoid(inj.float()/HC)
    f_sep=(rr + prev.float()[:,None,:]*ii[:,:,None]).to(torch.bfloat16).view(M,H)
    # fma emulate using float64 single-round? python math.fma unavailable? use float64 not same; just check sep
    print("trial",trial,"prod==torch_sep", (ro_ref==f_sep).all().item(), "mono==torch_sep", (ro_mono==f_sep).all().item(), "mono==prod",(ro_mono==ro_ref).all().item())
    idx=torch.nonzero((ro_ref!=ro_mono).flatten()).flatten()
    for k in idx[:6]:
        k=k.item(); m=k//H; d=k%H; s=d//HID; i=d%HID
        rv=rr[m,s,i]; bv=prev.float()[m,i]; iv=ii[m,s]
        print(f"  k={k} s={s} res={hidden.flatten()[k].item():.8g} prev={prev.flatten()[m*HID+i].item():.8g} injs={inj.float()[m,s].item():.8g} prod={ro_ref.flatten()[k].item():.8g} mono={ro_mono.flatten()[k].item():.8g} exact={rv.item()+bv.item()*iv.item():.10g}")
