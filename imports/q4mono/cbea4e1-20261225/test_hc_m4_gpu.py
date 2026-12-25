import sys, torch, ctypes
sys.path.insert(0,'/workspace/q4mono')
import mono_engine as me
dev=torch.device('cuda:0')
torch.manual_seed(0)
M=4; HID=2048; HC=4; LORA=256; H=HC*HID
norm=(1+0.1*torch.randn(H,device=dev)).to(torch.bfloat16)
wdown=(torch.randn(272,H,device=dev)*0.02).to(torch.bfloat16)
wup=(torch.randn(H,256,device=dev)*0.02).to(torch.bfloat16)
hidden=torch.randn(M,H,device=dev,dtype=torch.bfloat16)
prev=torch.randn(M,HID,device=dev,dtype=torch.bfloat16)
inj_logits=torch.randn(M,4,device=dev,dtype=torch.bfloat16)
def ref(hidden,prev,inj_logits):
    h=hidden.float().view(M,HC,HID)
    inj=2*torch.sigmoid(inj_logits.float()/HC)
    ro=(h+prev.float()[:,None,:]*inj[:,:,None]).to(torch.bfloat16)
    x=ro.float(); rrms=torch.rsqrt((x*x).mean(dim=-1,keepdim=True)+1e-6)
    xn=(x*rrms*(1+norm.float().view(1,HC,HID))).to(torch.bfloat16).view(M,H)
    out=(xn.float() @ wdown.float().T).to(torch.bfloat16)
    lora=out[:,:256].float()/HC
    lora=(lora*torch.sigmoid(lora)).to(torch.bfloat16)
    gate=(lora.float() @ wup.float().T).to(torch.bfloat16).view(M,HC,HID)
    bi=(torch.sigmoid(gate.float())*xn.float().view(M,HC,HID)).mean(dim=1).to(torch.bfloat16)
    return ro.view(M,H),bi,out[:,256:260].contiguous()
def run(hidden,prev,inj,kind):
    hc=me.HCWeights.__new__(me.HCWeights); hc.norm=norm; hc.w_down=wdown; hc.w_up=wup
    ws=me.HCWorkspace(dev,4); hp=me.HP(); me._fill_hp(hp,hidden,prev,inj,hc,ws); hp.M=M
    rc=me.load_libs()['split'].q4_split_hc_launch(ctypes.byref(hp),me.stream_ptr()); assert rc==0
    torch.cuda.synchronize()
    return ws.ro[:M].clone(), ws.bi[:M].clone(), ws.inj[:M].clone(), [tuple(x.shape) for x in (ws.ro[:M],ws.bi[:M],ws.inj[:M])]
r=ref(hidden,prev,inj_logits)
o=run(hidden,prev,inj_logits,'base')
print('dtypes',hidden.dtype,prev.dtype,inj_logits.dtype)
for i,n in enumerate(['ro','bi','inj']):
    print(n, (r[i].float()-o[i].float()).abs().max().item())
# noncontiguous hidden/prev/inj slices
hb=torch.randn(8,H,device=dev,dtype=torch.bfloat16); hidden_nc=hb[::2]
pb=torch.randn(8,HID,device=dev,dtype=torch.bfloat16); prev_nc=pb[::2]
ib=torch.randn(8,4,device=dev,dtype=torch.bfloat16); inj_nc=ib[::2]
print('strides',hidden_nc.stride(),prev_nc.stride(),inj_nc.stride())
r2=ref(hidden_nc,prev_nc,inj_nc); o2=run(hidden_nc,prev_nc,inj_nc,'nc')
for i,n in enumerate(['ro','bi','inj']): print('nc',n,(r2[i].float()-o2[i].float()).abs().max().item())
# contiguous copy
r3=ref(hidden_nc.contiguous(),prev_nc.contiguous(),inj_nc.contiguous()); o3=run(hidden_nc.contiguous(),prev_nc.contiguous(),inj_nc.contiguous(),'ncc')
for i,n in enumerate(['ro','bi','inj']): print('ncc',n,(r3[i].float()-o3[i].float()).abs().max().item())
