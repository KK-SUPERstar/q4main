import sys, ctypes, torch
sys.path.insert(0,'/workspace/q4mono')
import mono_engine as me
from mono_engine import *
dev=torch.device('cuda:0'); M=3
wa=HCWeights(dev,100); wm=HCWeights(dev,101); gw=GDNWeights(dev,102); mw=MoEWeights(dev,103)
l1=GDNLayer(dev,M,gw,mw,wa,wm); l2=GDNLayer(dev,M,gw,mw,wa,wm)
torch.manual_seed(104)
hidden=(torch.randn(M,8192,device=dev)*0.5).to(torch.bfloat16).contiguous()
pmlp=(torch.randn(M,2048,device=dev)*0.3).to(torch.bfloat16).contiguous()
pinj=(torch.randn(M,4,device=dev)*0.3).to(torch.bfloat16).contiguous()
# path A: engine split (identity allreduce)
ro,inj,attn=l1.mixer(hidden,pmlp,pinj)
ro2,inj2,mlp=l1.mlp(ro,attn,inj)
torch.cuda.synchronize()
# path B: old fused layer on cloned state (zeros initialized both)
libold=ctypes.CDLL('/workspace/build/libq4gdnlayer.so'); libold.q4_gdn_layer_launch.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
ha=HP(); me._fill_hp(ha, hidden, pmlp, pinj, l2.wa, l2.hca); ha.M=M
hm=HP(); me._fill_hp(hm, l2.hca.ro, l2.gws.out, l2.hca.inj, l2.wm, l2.hcm); hm.M=M
lp=LP(); lp.hc_attn=ha; lp.gdn=l2._gdn_param(); lp.hc_mlp=hm; lp.moe=l2._moe_param(); lp.M=M
assert libold.q4_gdn_layer_launch(ctypes.byref(lp), stream_ptr())==0; torch.cuda.synchronize()
def rep(n,a,b):
    d=(a.float()-b.float()).abs(); print(f'{n:10s} max_abs={d.max().item():.3e} exact={(a==b).float().mean().item():.4f}')
rep('attn', attn, l2.gws.out); rep('mlp', mlp, l2.mws.out); rep('hidden', ro2, l2.hcm.ro); rep('inj', inj2, l2.hcm.inj)
