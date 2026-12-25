import torch, triton, triton.language as tl, os
D='/workspace/q4mono/prod_mono_1225/moe_exact1/router_dbg.pt'
z=torch.load(D); logits_b=z['logits'].cuda(); tw_ref=z['tw'].cuda(); ti_ref=z['ti'].cuda()
M,E=logits_b.shape; k=8
@triton.jit
def dbg(inp, ow, oi, omax, oexp, osum, oprob, onorm, M, E, k,
        BLOCK_ROWS: tl.constexpr, BLOCK_E: tl.constexpr):
    pid=tl.program_id(0)
    rows=tl.arange(0,BLOCK_ROWS)+pid*BLOCK_ROWS
    valid=rows<M
    cols=tl.arange(0,BLOCK_E)
    vc=cols<E
    lg=tl.load(inp+rows[:,None]*E+cols[None,:], mask=valid[:,None]&vc[None,:], other=-float('inf')).to(tl.float32)
    mx=tl.max(lg,axis=1)[:,None]
    ex=tl.exp(lg-mx)
    sm=tl.sum(ex,axis=1)[:,None]
    pr=ex/(sm+1e-8)
    tl.store(omax+rows[:,None]*E+cols[None,:], tl.broadcast_to(mx,(BLOCK_ROWS,BLOCK_E)), mask=valid[:,None]&vc[None,:])
    tl.store(oexp+rows[:,None]*E+cols[None,:], ex, mask=valid[:,None]&vc[None,:])
    tl.store(osum+rows[:,None]*E+cols[None,:], tl.broadcast_to(sm,(BLOCK_ROWS,BLOCK_E)), mask=valid[:,None]&vc[None,:])
    tl.store(oprob+rows[:,None]*E+cols[None,:], pr, mask=valid[:,None]&vc[None,:])
    sel=tl.zeros([BLOCK_ROWS],dtype=tl.float32)
    for ki in range(k):
        cv,ci=tl.max(pr,axis=1,return_indices=True)
        tl.store(ow+rows*k+ki, cv, mask=valid)
        tl.store(oi+rows*k+ki, ci, mask=valid)
        sel += cv
        pr=tl.where(cols[None,:]==ci[:,None], -float('inf'), pr)
    norm=sel+1e-8
    tl.store(onorm+rows, norm, mask=valid)
    for ki in range(k):
        idx=rows*k+ki
        val=tl.load(ow+idx, mask=valid)
        tl.store(ow+idx, val/norm, mask=valid)
ow=torch.empty((M,k),dtype=torch.float32,device='cuda'); oi=torch.empty((M,k),dtype=torch.int32,device='cuda')
omax=torch.empty((M,E),dtype=torch.float32,device='cuda'); oexp=torch.empty_like(omax); osum=torch.empty_like(omax); oprob=torch.empty_like(omax); onorm=torch.empty((M,),dtype=torch.float32,device='cuda')
dbg[(M,)](logits_b,ow,oi,omax,oexp,osum,oprob,onorm,M,E,k,BLOCK_ROWS=1,BLOCK_E=256,num_warps=1)
torch.cuda.synchronize()
print('dbg vs ref exact', int((ow==tw_ref).sum()), '/', tw_ref.numel(), 'max_abs', float((ow-tw_ref).abs().max()), 'ids', bool(torch.equal(oi.int(),ti_ref.int())))
print('ow row0', ow[0].tolist())
lg=logits_b.float(); mx=lg.max(dim=1,keepdim=True).values
e_tr=oexp; s_tr=osum
def cmp(name,a,b):
    eq=int((a==b).sum()); ulp=(a.view(torch.int32).long()-b.view(torch.int32).long()).abs().max().item()
    print(f'{name}: exact={eq}/{a.numel()} max_ulp={ulp} max_abs={float((a-b).abs().max()):.3g}')
e_torch=torch.exp(lg-mx)
c=torch.tensor(1.4426950408889634,dtype=torch.float32,device='cuda')
e_exp2=torch.exp2((lg-mx)*c)
cmp('exp triton vs torch.exp',e_tr,e_torch)
cmp('exp triton vs torch.exp2',e_tr,e_exp2)
cmp('max triton vs torch',omax[:,0],mx[:,0])
print('max triton',omax[:,0].tolist(),'torch',mx[:,0].tolist())
# sum tree candidates from exact Triton exp
e4=e_tr.view(M,64,4)
def trees(ee):
    out={}
    out['torch']=ee.sum(dim=1,keepdim=True)
    v=((e4[:,:,0]+e4[:,:,1])+e4[:,:,2])+e4[:,:,3]
    # down
    vd=v.clone()
    for d in [32,16,8,4,2,1]:
        vd=vd+torch.cat([vd[:,d:],torch.zeros((M,d),device=vd.device)] ,dim=1)
    out['down_local4']=vd[:,:1]
    vd2=e_tr.clone()
    # full 64-lane local4 then down already; also local sum order alternatives
    vx=v.clone()
    for d in [32,16,8,4,2,1]:
        vx=vx+vx[:,torch.arange(64,device='cuda')^d]
    out['xor_local4']=vx[:,:1]
    vp=v.clone()
    for d in [8,4,2,1]:
        old=vp.clone(); idx=torch.arange(64,device='cuda'); src=torch.where(idx>=d,idx-d,torch.zeros_like(idx))
        vp=torch.where(idx>=d, old[:,src]+old, old)
    odd=((torch.arange(64,device='cuda')>>4)&1)==1
    src2=torch.clamp((torch.arange(64,device='cuda')>>4)*16-1,min=0)
    vp=torch.where(odd,vp[:,src2]+vp,vp)
    vp=vp[:,31:32]+vp
    out['dpp_emul']=vp[:,63:64]
    return out
for name,s in trees(e_tr).items():
    cmp('sum '+name+' vs triton(exp=tr)',s,torch.stack([s_tr[:,0],s_tr[:,0]],1)[:,:1] if False else s_tr[:,:1])
# test sum variants with exp2
e4b=e_exp2.view(M,64,4); ee=e_exp2
# monkey reuse with different e4
def dpp_from(ee):
    e4x=ee.view(M,64,4)
    v=((e4x[:,:,0]+e4x[:,:,1])+e4x[:,:,2])+e4x[:,:,3]
    for d in [8,4,2,1]:
        old=v.clone(); idx=torch.arange(64,device='cuda'); src=torch.where(idx>=d,idx-d,torch.zeros_like(idx))
        v=torch.where(idx>=d,old[:,src]+old,old)
    odd=((torch.arange(64,device='cuda')>>4)&1)==1
    src2=torch.clamp((torch.arange(64,device='cuda')>>4)*16-1,min=0)
    v=torch.where(odd,v[:,src2]+v,v)
    v=v[:,31:32]+v
    return v[:,63:64]
cmp('sum dpp(exp2) vs triton',dpp_from(e_exp2),s_tr[:,:1])
# compare weights using exact triton intermediates and our emulated dpp with exp2
for nm,ee,ss in [('triton_exp+dpp',e_tr,dpp_from(e_tr)),('torch_exp+dpp',e_torch,dpp_from(e_torch)),('exp2+dpp',e_exp2,dpp_from(e_exp2)),('triton_exp+triton_sum',e_tr,s_tr)]:
    pr=ee/(ss+1e-8); vals,idx=torch.topk(pr,8,dim=1); w=vals/(vals.sum(dim=1,keepdim=True)+1e-8)
    cmp('w '+nm,w,tw_ref)
print('norm triton',onorm.tolist())
print('prob diff triton vs torch(exp triton)', float((oprob - e_tr/(s_tr+1e-8)).abs().max()))
