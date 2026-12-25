import torch, ctypes
z=torch.load('/workspace/q4mono/prod_mono_1225/moe_exact1/down_probe_inputs.pt')
x=z['x'].cuda().contiguous(); W=z['w2_used'].cuda().contiguous(); ref=z['cache3'].cuda(); tw=z['tw'].cuda()
M=int(z['M']); S=M*8; N=W.shape[1]; K=W.shape[2]
print('shapes', x.shape, W.shape, ref.shape, tw.shape)
lib=ctypes.CDLL('/workspace/q4mono/prod_mono_1225/moe_exact1/libmmac_down_probe.so')
lib.mmac_down_probe.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*3+[ctypes.c_void_p]
out=torch.empty((S*(N//16),16,16),dtype=torch.float32,device='cuda')
lib.mmac_down_probe(x.data_ptr(),W.data_ptr(),out.data_ptr(),S,K,N,torch.cuda.current_stream().cuda_stream)
torch.cuda.synchronize()
res=out[:,0,:].view(S,N//16,16).reshape(S,N)
res_b=(res*tw.reshape(S,1)).to(torch.bfloat16)
ref_f=ref.view(S,N)
neq=(res_b.view(torch.int16)!=ref_f.view(torch.int16))
print('down mmac*tw vs flaggems cache3 BF16 exact', int((~neq).sum()), '/', neq.numel(), 'neq', int(neq.sum()))
idx=neq.nonzero()[:20]
for i in idx:
    s,n=int(i[0]),int(i[1]); print(' diff',s,n,'mmac_w',float(res[s,n]*tw.reshape(S,1)[s,0]),'ref',float(ref_f[s,n]),'ulp',int(res_b[s,n].view(torch.int16))-int(ref_f[s,n].view(torch.int16)))
# also check raw rounding then weighting? maybe kernel weights before BF16 or after? compare both
raw_bf=(res).to(torch.bfloat16)
res_w_after=(raw_bf.float()*tw.reshape(S,1)).to(torch.bfloat16)
neq2=(res_w_after.view(torch.int16)!=ref_f.view(torch.int16))
print('down raw_bf16*then tw exact', int((~neq2).sum()), '/', neq2.numel(), 'neq', int(neq2.sum()))
# check final sum per (m) both from ref cache3 and from our res_b using sequential
r_ref=ref.sum(dim=1) # bf16? torch sum may accumulate
