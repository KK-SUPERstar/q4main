import ctypes, torch
lib=ctypes.CDLL("/workspace/build/libq4qsatail.so")
class P(ctypes.Structure):
    _fields_=[("attn",ctypes.c_void_p),("gate",ctypes.c_void_p),("w_o",ctypes.c_void_p),("gated",ctypes.c_void_p),("out",ctypes.c_void_p),("sync_cnt",ctypes.c_void_p),("sync_rel",ctypes.c_void_p),("M",ctypes.c_int)]
lib.q4_qsa_tail_launch.argtypes=[ctypes.POINTER(P),ctypes.c_void_p]; lib.q4_qsa_tail_launch.restype=ctypes.c_int
for M in (1,3,4):
    torch.manual_seed(200+M)
    attn=torch.randn(M,8,256,device='cuda',dtype=torch.bfloat16)
    gate=torch.randn(M,8,256,device='cuda',dtype=torch.bfloat16)
    w_o=(0.02*torch.randn(2048,2048,device='cuda')).to(torch.bfloat16)
    gated=torch.empty(M,2048,device='cuda',dtype=torch.bfloat16); out=torch.empty(M,2048,device='cuda',dtype=torch.bfloat16)
    cnt=torch.zeros(8,device='cuda',dtype=torch.int32); rel=torch.zeros(8,device='cuda',dtype=torch.int32)
    sig=torch.sigmoid(gate.float()).to(torch.bfloat16)
    rg=(attn.float()*sig.float()).to(torch.bfloat16).view(M,2048)
    ro=(rg.float() @ w_o.float().T).to(torch.bfloat16)
    p=P(attn.data_ptr(),gate.data_ptr(),w_o.data_ptr(),gated.data_ptr(),out.data_ptr(),cnt.data_ptr(),rel.data_ptr(),M)
    rc=lib.q4_qsa_tail_launch(ctypes.byref(p),torch.cuda.current_stream().cuda_stream); torch.cuda.synchronize()
    def err(a,b):
        d=(a.float()-b.float()).abs(); return float(d.max()), float((d==0).float().mean())
    print(f"M={M} rc={rc} gated={err(gated.view(M,2048),rg)} out={err(out,ro)}",flush=True)
    ev0=torch.cuda.Event(True); ev1=torch.cuda.Event(True)
    for _ in range(10): lib.q4_qsa_tail_launch(ctypes.byref(p),torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize(); ev0.record()
    for _ in range(50): lib.q4_qsa_tail_launch(ctypes.byref(p),torch.cuda.current_stream().cuda_stream)
    ev1.record(); torch.cuda.synchronize()
    print(f"TIMING M={M} us={ev0.elapsed_time(ev1)*1000/50:.2f}",flush=True)
