import torch, ctypes
z=torch.load('/workspace/q4mono/prod_mono_1225/moe_exact1/mmac_probe_inputs.pt')
x=z['x'].cuda(); W=z['w13_used'].cuda().contiguous(); ref=z['cache1'].cuda()
M=z['x'].shape[0]; S=M*8; N=W.shape[1]; K=W.shape[2]
# sanity shapes
print('shapes', x.shape, x.dtype, W.shape, ref.shape)
lib=ctypes.CDLL('/workspace/q4mono/prod_mono_1225/moe_exact1/libmmac_probe.so')
lib.mmac_chain_probe.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*4+[ctypes.c_void_p]
out=torch.empty((S*(N//16),16,16),dtype=torch.float32,device='cuda')
lib.mmac_chain_probe(x.data_ptr(),W.data_ptr(),out.data_ptr(),M,K,N,8,torch.cuda.current_stream().cuda_stream)
torch.cuda.synchronize()
# gather row0 for each tile
res=out[:,0,:].view(S,N//16,16).reshape(S,N)
ref_f=ref.view(S,N)
res_b=res.to(torch.bfloat16)
neq=(res_b.view(torch.int16)!=ref_f.view(torch.int16))
print('mmac vs flaggems cache1 BF16 exact', int((~neq).sum()), '/', neq.numel(), 'neq', int(neq.sum()))
idx=neq.nonzero()[:10]
for i in idx:
    s,n=int(i[0]),int(i[1]); print(' diff',s,n,'mmac',float(res[s,n]),'ref',float(ref_f[s,n]),'ulp',int(res_b[s,n].view(torch.int16))-int(ref_f[s,n].view(torch.int16)))
# compare fp32 bitwise to ref? ref is bf16, only rounded compare
# also compare old mono H
Hm=z['H_mono'].view(S,N).cuda()
neqm=(Hm.view(torch.int16)!=ref_f.view(torch.int16))
print('mono old vs ref neq', int(neqm.sum()), 'mmac vs old neq', int((res_b.view(torch.int16)!=Hm.view(torch.int16)).sum()))
