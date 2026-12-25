import torch, triton, triton.language as tl
@triton.jit
def k(x_ptr,o_ptr,BLOCK:tl.constexpr):
    pid=tl.program_id(0)
    ii=tl.arange(0,4)[:,None]*BLOCK+tl.arange(0,BLOCK)[None,:]
    x=tl.load(x_ptr+ii)
    s=tl.sum(tl.sum(x*x,axis=1),axis=0)
    tl.store(o_ptr+pid,s)
x=torch.randn(4,2048,device='cuda',dtype=torch.float32); o=torch.empty(1,device='cuda',dtype=torch.float32)
h=k[(1,)](x,o,BLOCK=512)
print("\n".join(h.asm['llir'].splitlines()[0:82]))
