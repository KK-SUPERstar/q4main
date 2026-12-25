import ctypes, torch
lib=ctypes.CDLL('/workspace/q4mono/dbg_sig.so'); lib.dbg_sig.argtypes=[ctypes.c_void_p]*4+[ctypes.c_void_p]
x=torch.tensor([-1.015625,0.5,-0.3,1.7],device='cuda',dtype=torch.bfloat16)
a=torch.empty(4,device='cuda',dtype=torch.float32); b=torch.empty(4,device='cuda',dtype=torch.float32)
lib.dbg_sig(x.data_ptr(),a.data_ptr(),b.data_ptr(),4,torch.cuda.current_stream().cuda_stream); torch.cuda.synchronize()
t=2.0*torch.sigmoid(x.float()*0.25)
for i in range(4):
    print(float(x[i]), hex(a[i].view(torch.int32).item()), hex(b[i].view(torch.int32).item()), hex(t[i].view(torch.int32).item()), a[i].item(), b[i].item(), t[i].item())
