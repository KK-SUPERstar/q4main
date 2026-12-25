import torch,triton,triton.language as tl,ctypes
z=torch.load("/workspace/q4mono/prod_mono_1225/moe_exact1/router_dbg.pt"); lb=z["logits"].cuda().float(); M,E=lb.shape; tw=z["tw"].cuda()
@triton.jit
def dbg(inp, oexp, osum, M, E, BLOCK_ROWS: tl.constexpr, BLOCK_E: tl.constexpr):
    pid=tl.program_id(0); rows=tl.arange(0,BLOCK_ROWS)+pid*BLOCK_ROWS; valid=rows<M; cols=tl.arange(0,BLOCK_E)
    lg=tl.load(inp+rows[:,None]*E+cols[None,:]).to(tl.float32)
    mx=tl.max(lg,axis=1)[:,None]; ex=tl.exp(lg-mx); sm=tl.sum(ex,axis=1)[:,None]
    tl.store(oexp+rows[:,None]*E+cols[None,:], ex); tl.store(osum+rows[:,None]*E+cols[None,:], tl.broadcast_to(sm,(1,BLOCK_E)))
otr=torch.empty_like(lb); str_=torch.empty_like(lb)
dbg[(M,)](lb,otr,str_,M,E,BLOCK_ROWS=1,BLOCK_E=256,num_warps=1); torch.cuda.synchronize()
lib=ctypes.CDLL("/workspace/q4mono/prod_mono_1225/moe_exact1/libprobe_topk.so")
s=torch.empty(M,device="cuda"); e=torch.empty_like(lb); mx=torch.empty(M,device="cuda")
lib.probe_topk.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]; lib.probe_topk(lb.data_ptr(),s.data_ptr(),e.data_ptr(),mx.data_ptr(),M); torch.cuda.synchronize()
print("triton sum", str_[:,0].tolist())
print("probe  sum", s.tolist())
print("sum exact", int((s==str_[:,0]).sum()), "/3", "ulp", (s.view(torch.int32).long()-str_[:,0].view(torch.int32).long()).abs().tolist())
print("e exact", int((e==otr).sum()), "/", e.numel())
e4=e.view(M,64,4); v=((e4[:,:,0]+e4[:,:,1])+e4[:,:,2])+e4[:,:,3]
for d in [8,4,2,1]:
 old=v.clone(); idx=torch.arange(64,device="cuda"); src=torch.where(idx>=d,idx-d,torch.zeros_like(idx)); v=torch.where(idx>=d,old[:,src]+old,old)
odd=((torch.arange(64,device="cuda")>>4)&1)==1; src2=torch.clamp((torch.arange(64,device="cuda")>>4)*16-1,min=0); v=torch.where(odd,v[:,src2]+v,v); v=v[:,31:32]+v
print("py dpp sum", v[:,63].tolist(), "exact", int((v[:,63]==str_[:,0]).sum()))
print("probe vs py", int((v[:,63]==s).sum()))
es=(((e4[:,:,0]+e4[:,:,1])+e4[:,:,2])+e4[:,:,3]); print("local es", es[0,:4].tolist())
