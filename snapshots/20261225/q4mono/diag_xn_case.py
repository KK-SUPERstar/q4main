import sys,torch,triton,triton.language as tl,numpy as np
sys.path.insert(0,'/workspace/q4mono')
import mono_engine as me, ctypes
from real_weights import Checkpoint,pack_hc
from vllm.models.qwen4_exp.amd.ops import hc as phc
HID,HC,HD=8192,4,2048
@triton.jit
def ksum(x_ptr,s_ptr,r_ptr,w_ptr,y_ptr,BLOCK:tl.constexpr):
    ii=tl.arange(0,4)[:,None]*BLOCK+tl.arange(0,BLOCK)[None,:]
    x=tl.load(x_ptr+ii)
    ss=tl.sum(tl.sum(x*x,axis=1),axis=0)
    rr=tl.rsqrt(ss/2048.0+1e-6)
    w=tl.load(w_ptr+ii)
    tl.store(s_ptr,ss); tl.store(r_ptr,rr)
    y=tl.load(x_ptr+ii)*rr; y+=y*w
    tl.store(y_ptr+ii,y)
torch.manual_seed(3109)
M=3; dev=torch.device('cuda:0')
hidden=torch.randn(M,HID,device=dev,dtype=torch.bfloat16)
prev=torch.randn(M,HD,device=dev,dtype=torch.bfloat16)
inj=torch.randn(M,HC,device=dev,dtype=torch.bfloat16)
cp=Checkpoint('/workspace/migrated/model_qwen4_exp'); hw=pack_hc(cp,'model.language_model.layers.0.mlp_hyper_connection',dev)
ro_ref,xn_ref=phc._hc_combine_norm(hidden,prev,inj,hw.norm,1e-6,4)
# row1 stream0
x=ro_ref[1,0:2048].float().contiguous()
# triton kernel shape [4,512]
s=torch.empty(1,device=dev); r=torch.empty(1,device=dev); y=torch.empty(2048,device=dev)
w=hw.norm.float()
ksum[(1,)](x,s,r,w,y,BLOCK=512)
torch.cuda.synchronize()
print('triton ss',hex(s.item().__int__() if False else np.float32(s.item()).view(np.uint32)), s.item())
print('triton rr',hex(np.float32(r.item()).view(np.uint32)), r.item())
# numpy exact tree
def tree16(v,base):
    odd=((v[base+15]+v[base+7])+(v[base+11]+v[base+3]))+((v[base+13]+v[base+5])+(v[base+9]+v[base+1]))
    even=((v[base+14]+v[base+6])+(v[base+10]+v[base+2]))+((v[base+12]+v[base+4])+(v[base+8]+v[base+0]))
    return odd+even
def warp64(v):
    r=[tree16(v,0),tree16(v,16),tree16(v,32),tree16(v,48)]
    return (r[3]+r[2])+(r[1]+r[0])
def sim_row(xflat):
    vals=np.zeros(8,np.float32); g0=np.zeros((2,2,64),np.float32); g1=np.zeros((2,2,64),np.float32)
    for tid in range(256):
        wr=(tid>>7)&1; wc=(tid>>6)&1; lane=tid&63; col=wc*256+lane*4
        for tgt,grp in ((wr,g0),(wr+2,g1)):
            z=xflat[tgt*512+col:tgt*512+col+4]; sq=z*z; grp[wr,wc,lane]=((sq[0]+sq[1])+sq[2])+sq[3]
    for wr in range(2):
        for wc in range(2):
            vals[wr*2+wc]=warp64(g0[wr,wc]); vals[4+wr*2+wc]=warp64(g1[wr,wc])
    s0,s1,s2,s3,s4,s5,s6,s7=vals
    print('parts', [hex(np.float32(q).view(np.uint32)) for q in vals])
    return ((s0+s1)+(s4+s5))+((s2+s3)+(s6+s7))
ss_sim=sim_row(x.cpu().numpy())
print('sim ss',hex(np.float32(ss_sim).view(np.uint32)), ss_sim)
rr_sim=np.float32(1.0)/np.sqrt(ss_sim/np.float32(2048.0)+np.float32(1e-6))
print('sim rr',hex(rr_sim.view(np.uint32)), rr_sim)
# compare y to prod xn
col=1060
yv=y.cpu(); xr=xn_ref[1,0:2048].float().cpu()
print('y_tri',yv[col].item(),hex(np.float32(yv[col].item()).view(np.uint32)))
print('xn_ref',xr[col].item(),hex(np.float32(xr[col].item()).view(np.uint32)))
print('out x',x[col].item(),'w',w[col].item())
# compare local mono output
lib=ctypes.CDLL('/workspace/build/libq4layersplit.so')
me.load_libs()
ws=me.HCWorkspace(dev,4); p=me.HP(); me._fill_hp(p,hidden,prev,inj,hw,ws); p.M=M
assert lib.q4_split_hc_launch(ctypes.byref(p),me.stream_ptr())==0
torch.cuda.synchronize()
mono_xn=ws.xn[1,0:2048].float().cpu()
d=(mono_xn-xr).abs(); nz=torch.nonzero(d!=0).flatten().tolist()
print('nz',nz[:5], 'mono',mono_xn[nz].tolist()[:5] if nz else [], 'prod',xr[nz].tolist()[:5] if nz else [])
