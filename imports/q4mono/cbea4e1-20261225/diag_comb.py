import ctypes, torch
lib=ctypes.CDLL('/workspace/q4mono/dbg_comb.so'); lib.dbg_comb.argtypes=[ctypes.c_void_p]*5
r=torch.tensor([-0.421875],device='cuda',dtype=torch.bfloat16)
b=torch.tensor([1.53125],device='cuda',dtype=torch.bfloat16)
inj=torch.tensor([-1.015625],device='cuda',dtype=torch.bfloat16)
o=torch.empty(4,device='cuda',dtype=torch.float32)
lib.dbg_comb(r.data_ptr(),b.data_ptr(),inj.data_ptr(),o.data_ptr(),torch.cuda.current_stream().cuda_stream); torch.cuda.synchronize()
for n,v in zip(['sig','sep','fma','prod'],o.tolist()):
    u=torch.tensor([v],dtype=torch.float32).view(torch.int32).item() & 0xffffffff
    print(n,v,hex(u))
