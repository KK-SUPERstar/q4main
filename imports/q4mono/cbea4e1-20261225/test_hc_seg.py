import ctypes, time, torch, math
lib = ctypes.CDLL("/workspace/build/libq4hcseg.so")
class P(ctypes.Structure):
    _fields_ = [("residual",ctypes.c_void_p),("prev_block",ctypes.c_void_p),("prev_inj",ctypes.c_void_p),
        ("norm_w",ctypes.c_void_p),("w_down",ctypes.c_void_p),("w_up",ctypes.c_void_p),
        ("residual_out",ctypes.c_void_p),("xn",ctypes.c_void_p),("lora",ctypes.c_void_p),
        ("injection",ctypes.c_void_p),("block_input",ctypes.c_void_p),
        ("sync_cnt",ctypes.c_void_p),("sync_rel",ctypes.c_void_p),
        ("M",ctypes.c_int),("has_prev",ctypes.c_int),("eps",ctypes.c_float)]
lib.q4_hc_seg_launch.argtypes=[ctypes.POINTER(P),ctypes.c_void_p]
lib.q4_hc_seg_launch.restype=ctypes.c_int

def ref(residual, prev_block, prev_inj, norm_w, w_down, w_up, has_prev):
    M=residual.shape[0]
    if has_prev:
        sc=(2*torch.sigmoid(prev_inj.float()/4)).unsqueeze(-1)  # [M,4,1]
        ro=(residual.float().view(M,4,2048)+prev_block.float().unsqueeze(1)*sc).to(torch.bfloat16).view(M,8192)
    else:
        ro=residual.clone()
    x=ro.float().view(M,4,2048)
    rrms=torch.rsqrt((x*x).mean(-1,keepdim=True)+1e-5)
    y=(x*rrms); y=y+y*norm_w.float().view(1,4,2048)
    xn=y.to(torch.bfloat16).view(M,8192)
    d=(xn.float() @ w_down.float().T).to(torch.bfloat16)
    lora=(d[:,:256].float()/4); lora=(lora*torch.sigmoid(lora)).to(torch.bfloat16)
    inj=d[:,256:260].clone()
    gate=(lora.float() @ w_up.float().T).to(torch.bfloat16).float().view(M,4,2048)
    bi=((torch.sigmoid(gate)*xn.float().view(M,4,2048)).sum(1)/4).to(torch.bfloat16)
    return ro.view(M,8192), xn, lora, inj, bi

for M in (1,3,4):
    torch.manual_seed(100+M)
    residual=torch.randn(M,8192,device='cuda',dtype=torch.bfloat16)
    prev_block=torch.randn(M,2048,device='cuda',dtype=torch.bfloat16)
    prev_inj=torch.randn(M,4,device='cuda',dtype=torch.bfloat16)
    norm_w=(1+0.1*torch.randn(8192,device='cuda')).to(torch.bfloat16)
    w_down=(0.02*torch.randn(272,8192,device='cuda')).to(torch.bfloat16)
    w_up=(0.02*torch.randn(8192,256,device='cuda')).to(torch.bfloat16)
    ro=torch.empty(M,8192,device='cuda',dtype=torch.bfloat16)
    xn=torch.empty(M,8192,device='cuda',dtype=torch.bfloat16)
    lora=torch.empty(M,256,device='cuda',dtype=torch.bfloat16)
    inj=torch.empty(M,4,device='cuda',dtype=torch.bfloat16)
    bi=torch.empty(M,2048,device='cuda',dtype=torch.bfloat16)
    cnt=torch.zeros(8,device='cuda',dtype=torch.int32); rel=torch.zeros(8,device='cuda',dtype=torch.int32)
    for hp in (0,1):
        rro,rxn,rlora,rinj,rbi=ref(residual,prev_block,prev_inj,norm_w,w_down,w_up,hp)
        p=P(residual.data_ptr(), prev_block.data_ptr() if hp else 0, prev_inj.data_ptr() if hp else 0,
            norm_w.data_ptr(), w_down.data_ptr(), w_up.data_ptr(),
            ro.data_ptr(), xn.data_ptr(), lora.data_ptr(), inj.data_ptr(), bi.data_ptr(),
            cnt.data_ptr(), rel.data_ptr(), M, hp, 1e-5)
        rc=lib.q4_hc_seg_launch(ctypes.byref(p), torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        assert rc==0, rc
        def err(a,b): 
            d=(a.float()-b.float()).abs(); return float(d.max()), float((d==0).float().mean())
        e_ro=err(ro,rro); e_xn=err(xn,rxn); e_lo=err(lora,rlora); e_inj=err(inj,rinj); e_bi=err(bi,rbi)
        print(f"M={M} has_prev={hp} ro={e_ro} xn={e_xn} lora={e_lo} inj={e_inj} bi={e_bi}",flush=True)
    # timing (prev active path)
    ev0=torch.cuda.Event(True); ev1=torch.cuda.Event(True)
    for _ in range(10): lib.q4_hc_seg_launch(ctypes.byref(P(residual.data_ptr(),prev_block.data_ptr(),prev_inj.data_ptr(),norm_w.data_ptr(),w_down.data_ptr(),w_up.data_ptr(),ro.data_ptr(),xn.data_ptr(),lora.data_ptr(),inj.data_ptr(),bi.data_ptr(),cnt.data_ptr(),rel.data_ptr(),M,1,1e-5)), torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize(); ev0.record()
    for _ in range(50): lib.q4_hc_seg_launch(ctypes.byref(P(residual.data_ptr(),prev_block.data_ptr(),prev_inj.data_ptr(),norm_w.data_ptr(),w_down.data_ptr(),w_up.data_ptr(),ro.data_ptr(),xn.data_ptr(),lora.data_ptr(),inj.data_ptr(),bi.data_ptr(),cnt.data_ptr(),rel.data_ptr(),M,1,1e-5)), torch.cuda.current_stream().cuda_stream)
    ev1.record(); torch.cuda.synchronize()
    print(f"TIMING M={M} us={ev0.elapsed_time(ev1)*1000/50:.2f}",flush=True)
