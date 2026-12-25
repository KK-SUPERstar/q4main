import ctypes, torch, sys
sys.path.insert(0,'/workspace/q4mono')
from vllm.models.qwen4_exp.amd.ops.hc import hc_silu
lib=ctypes.CDLL('/workspace/q4mono/test_sig_exact.so'); lib.test_sig.argtypes=[ctypes.c_void_p]*2+[ctypes.c_int,ctypes.c_void_p]
dev='cuda'; N=1<<20; rows=N//256
torch.manual_seed(11); x=(torch.randn(rows,256,device=dev)*3).to(torch.bfloat16)
# production silu
ref=hc_silu(x,4); torch.cuda.synchronize()
g=x.reshape(-1).contiguous(); out=torch.empty(10*N,device=dev,dtype=torch.float32)
lib.test_sig(g.data_ptr(),out.data_ptr(),N,torch.cuda.current_stream().cuda_stream); torch.cuda.synchronize()
xv=g.float()*0.25
for i,name in [(0,'__expf'),(1,'expf'),(2,'exp2f'),(3,'fdiv+__expf')]:
    sig=out[i*N:(i+1)*N]
    y=(xv*sig).to(torch.bfloat16).reshape(rows,256)
    neq=int((y.view(torch.int16)!=ref.view(torch.int16)).sum())
    print(f'{name}: silu neq={neq}/{N} rate={neq/N:.3e}')
