import sys,ctypes,torch
sys.path.insert(0,'/workspace/q4mono')
import mono_engine as me
from mono_engine import *
dev='cuda'; M=3
gw=GDNWeights(dev,202); mw=MoEWeights(dev,203); wa=HCWeights(dev,200); wm=HCWeights(dev,201)
l=GDNLayer(dev,M,gw,mw,wa,wm)
l.gws.conv_state.copy_(torch.randn_like(l.gws.conv_state)*0.1); l.gws.ssm_state.copy_(torch.randn_like(l.gws.ssm_state)*0.1)
l.hca.bi.copy_((torch.randn_like(l.hca.bi.float())*0.5).to(torch.bfloat16))
p=l._gdn_param()
L=ctypes.CDLL('/workspace/build/libgdnbench.so')
for m in (0,1,2,4,8,16,31): getattr(L,f'run_gdnmode{m}').argtypes=[ctypes.c_void_p,ctypes.c_void_p]
def bench(fn,n=40):
    for _ in range(2): fn(ctypes.byref(p), stream_ptr())
    torch.cuda.synchronize(); g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn(ctypes.byref(p), stream_ptr())
    torch.cuda.synchronize(); e0=torch.cuda.Event(True); e1=torch.cuda.Event(True); e0.record()
    for _ in range(n): g.replay()
    e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1)*1000/n
for m,name in ((0,'gdn_full'),(1,'gdn_no_gemv'),(2,'gdn_no_conv'),(4,'gdn_no_scan'),(8,'gdn_no_norm'),(16,'gdn_no_outproj'),(31,'gdn_empty')):
    print(name, round(bench(getattr(L,f'run_gdnmode{m}')),1), flush=True)
