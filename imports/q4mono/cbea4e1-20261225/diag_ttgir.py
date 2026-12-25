import sys, torch, triton, triton.language as tl
sys.path.insert(0,'/workspace/q4mono')
@triton.jit
def k(x_ptr,o_ptr,BLOCK:tl.constexpr):
    pid=tl.program_id(0)
    tid=tl.arange(0,4)[:,None]
    ii=tid*BLOCK+tl.arange(0,BLOCK)[None,:]
    x=tl.load(x_ptr+ii)
    s=tl.sum(tl.sum(x*x,axis=1),axis=0)
    tl.store(o_ptr+pid,s)
x=torch.randn(4,2048,device='cuda',dtype=torch.float32); o=torch.empty(1,device='cuda',dtype=torch.float32)
h=k[(1,)](x,o,BLOCK=512)
print('TYPE',type(h))
try:
    asm=h.asm
    print('KEYS',list(asm.keys()))
    for key in ('ttgir','ttir'):
        if key in asm:
            for line in asm[key].splitlines():
                if 'blocked' in line or 'reduce' in line or 'tt.reduce' in line:
                    print(key, line[:300])
except Exception as e: print('ERR',e)
