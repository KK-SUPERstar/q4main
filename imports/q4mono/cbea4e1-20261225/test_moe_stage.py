import sys,ctypes,torch
sys.path.insert(0,'/workspace/q4mono')
from mono_engine import *
dev='cuda'; M=3
mw=MoEWeights(dev,203); wa=HCWeights(dev,200); wm=HCWeights(dev,201); gw=GDNWeights(dev,202)
l=GDNLayer(dev,M,gw,mw,wa,wm)
l.hcm.bi.copy_((torch.randn_like(l.hcm.bi.float())*0.5).to(torch.bfloat16))
p=l._moe_param(); p.epoch_base=0
L=ctypes.CDLL('/workspace/build/libmoebench.so')
for m in (0,1,2,4,16,23): getattr(L,f'run_moemode{m}').argtypes=[ctypes.c_void_p,ctypes.c_void_p]
def bench(fn,n=40):
    for _ in range(2): fn(ctypes.byref(p), stream_ptr())
    torch.cuda.synchronize(); g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn(ctypes.byref(p), stream_ptr())
    torch.cuda.synchronize(); e0=torch.cuda.Event(True); e1=torch.cuda.Event(True); e0.record()
    for _ in range(n): g.replay()
    e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1)*1000/n
for m,name in ((0,'moe_full'),(1,'moe_no_router'),(2,'moe_no_topk'),(4,'moe_no_upgate'),(16,'moe_no_down'),(23,'moe_empty')):
    print(name, round(bench(getattr(L,f'run_moemode{m}')),1), flush=True)
