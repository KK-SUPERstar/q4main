import ctypes, torch, triton, triton.language as tl
@triton.jit
def sig_k(g_ptr, o_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    offs=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK); m=offs<N
    x=tl.load(g_ptr+offs, mask=m, other=0.).to(tl.float32)
    tl.store(o_ptr+offs, tl.sigmoid(x), mask=m)
lib=ctypes.CDLL('/workspace/q4mono/test_sig_exact.so'); lib.test_sig.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
dev='cuda'
N=1<<20
torch.manual_seed(7)
g=(torch.randn(N,device=dev)*5).to(torch.bfloat16)
# include exact failing values first 4
fix=torch.tensor([1.6171875,-6.71875,-8.625,-0.7109375],device=dev,dtype=torch.bfloat16); g[:4]=fix
o=torch.empty(N,device=dev,dtype=torch.float32); sig_k[(triton.cdiv(N,1024),)](g,o,N=N,BLOCK=1024); torch.cuda.synchronize()
out=torch.empty(10*N,device=dev,dtype=torch.float32); lib.test_sig(g.data_ptr(),out.data_ptr(),N,torch.cuda.current_stream().cuda_stream); torch.cuda.synchronize()
names=['1/(1+__expf)','1/(1+expf)','1/(1+exp2f)','fdiv_rn(1+__expf)','fdiv_rn(1+exp2f)','frcp_rn(1+__expf)','fdiv_rn(1+expf)','weird','fdiv_rn(1+__builtin_exp2f)','1/(1+__builtin_exp2f)']
for i,nm in enumerate(names):
    v=out[i*N:(i+1)*N]
    neq=int((v.view(torch.int32)!=o.view(torch.int32)).sum())
    print(f'{i} {nm:28s} neq={neq}/{N} exact={1-neq/N:.8f} fix_neq={int((v[:4].view(torch.int32)!=o[:4].view(torch.int32)).sum())} max={float((v-o).abs().max()):.3g}')
print('triton fix sig bits',[hex(x) for x in o[:4].view(torch.int32).tolist()],[float(x) for x in o[:4]])
for i in range(10):
    v=out[i*N:i*N+4]
    print(i,'fix bits',[hex(x) for x in v.view(torch.int32).tolist()],[float(x) for x in v])
