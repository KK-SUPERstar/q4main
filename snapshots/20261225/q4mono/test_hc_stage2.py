import ctypes,torch
L=ctypes.CDLL('/workspace/build/libhcbench2.so')
for m in (0,1,2,4,7): getattr(L,f'run_hcmode{m}').argtypes=[ctypes.c_void_p,ctypes.c_void_p]
class HP(ctypes.Structure):
    _fields_=[("residual",ctypes.c_void_p),("prev_block",ctypes.c_void_p),("prev_inj",ctypes.c_void_p),("norm_w",ctypes.c_void_p),("w_down",ctypes.c_void_p),("w_up",ctypes.c_void_p),("residual_out",ctypes.c_void_p),("xn",ctypes.c_void_p),("lora",ctypes.c_void_p),("injection",ctypes.c_void_p),("block_input",ctypes.c_void_p),("sync_cnt",ctypes.c_void_p),("sync_rel",ctypes.c_void_p),("M",ctypes.c_int),("has_prev",ctypes.c_int),("eps",ctypes.c_float)]
dev='cuda'; M=3
def d(shape): return (torch.randn(shape,device=dev)*0.02).to(torch.bfloat16)
res=d((M,8192)); pb=d((M,2048)); pi=d((M,4)); nw=d((8192,)); wd=d((272,8192)); wu=d((8192,256))
ro=d((M,8192)); xn=d((M,8192)); lo=d((M,256)); inj=d((M,4)); bi=d((M,2048)); sc=torch.zeros(1,dtype=torch.int32,device=dev); sr=torch.zeros(1,dtype=torch.int32,device=dev)
p=HP(res.data_ptr(),pb.data_ptr(),pi.data_ptr(),nw.data_ptr(),wd.data_ptr(),wu.data_ptr(),ro.data_ptr(),xn.data_ptr(),lo.data_ptr(),inj.data_ptr(),bi.data_ptr(),sc.data_ptr(),sr.data_ptr(),M,1,1e-6)
from torch.cuda import current_stream as stream
def bench(fn,n=40):
    for _ in range(2): fn(ctypes.byref(p), ctypes.c_void_p(stream().cuda_stream))
    torch.cuda.synchronize(); g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn(ctypes.byref(p), ctypes.c_void_p(stream().cuda_stream))
    torch.cuda.synchronize(); e0=torch.cuda.Event(True); e1=torch.cuda.Event(True); e0.record()
    for _ in range(n): g.replay()
    e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1)*1000/n
for m,name in ((0,'hc_full'),(1,'hc_noS0'),(2,'hc_noS1'),(4,'hc_noS2'),(7,'hc_empty')): print(name, round(bench(getattr(L,f'run_hcmode{m}')),1), flush=True)
