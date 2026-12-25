import sys, torch, triton, triton.language as tl, numpy as np
sys.path.insert(0,'/workspace/q4mono')
from real_weights import Checkpoint, pack_hc
@triton.jit
def k(block_ptr,res_ptr,inj_ptr,out_ptr,parts_ptr,sum_ptr,stride_block,stride_res,stride_inj,stride_out,
      HC_DIM:tl.constexpr,HC:tl.constexpr,BLOCK_SIZE:tl.constexpr):
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)
    NUM_TILES: tl.constexpr = triton.cdiv(HC_DIM, BLOCK_SIZE)
    NUM_TILES_PAD: tl.constexpr = triton.next_power_of_2(NUM_TILES)
    row=tl.program_id(0); stream=tl.program_id(1)
    offs_hc=tl.arange(0,HC_PAD); mask_hc=offs_hc<HC
    tile_ids=tl.arange(0,NUM_TILES_PAD)
    offs_inner=tile_ids[:,None]*BLOCK_SIZE+tl.arange(0,BLOCK_SIZE)[None,:]
    mask_inner=offs_inner<HC_DIM
    offs=stream*HC_DIM+offs_inner
    res=tl.load(res_ptr+row*stride_res+offs,mask_inner,other=0.0)
    inj=tl.load(inj_ptr+row*stride_inj+offs_hc,mask_hc,other=0.0)
    block=tl.load(block_ptr+row*stride_block+offs_inner,mask_inner,other=0.0)
    inj=2.0*tl.sigmoid(inj.to(tl.float32)/HC)
    inj=tl.sum(tl.where(offs_hc==stream,inj,0.0))
    out=(res.to(tl.float32)+block.to(tl.float32)*inj).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr+row*stride_out+offs,out,mask=mask_inner)
    out=out.to(tl.float32)
    parts=tl.sum(tl.sum(out*out,axis=1),axis=0)
    tl.store(parts_ptr+row*HC+stream,parts)
    tl.store(sum_ptr+row*HC+stream,parts)
dev=torch.device('cuda:0')
cp=Checkpoint('/workspace/migrated/model_qwen4_exp'); hw=pack_hc(cp,'model.language_model.layers.0.mlp_hyper_connection',dev)
# verify known failing seeds and random others
cases=[(3,3109),(4,4102)]+[(4,4100+i) for i in range(3)]
allx=[]; allsum=[]
for M,seed in cases:
    torch.manual_seed(seed)
    hidden=torch.randn(M,8192,device=dev,dtype=torch.bfloat16); prev=torch.randn(M,2048,device=dev,dtype=torch.bfloat16); inj=torch.randn(M,4,device=dev,dtype=torch.bfloat16)
    out=hidden.new_empty(hidden.shape); sums=torch.empty(M,4,device=dev,dtype=torch.float32)
    parts=torch.empty(M,4,device=dev,dtype=torch.float32)
    k[(M,4)](prev,hidden,inj,out,parts,sums,prev.stride(0),hidden.stride(0),inj.stride(0),out.stride(0),HC_DIM=2048,HC=4,BLOCK_SIZE=512)
    torch.cuda.synchronize()
    allx.append(out.view(M,4,2048).float().cpu().numpy()); allsum.append(sums.cpu().numpy())
xs=np.concatenate([a.reshape(-1,2048) for a in allx],axis=0); sums=np.concatenate([a.reshape(-1) for a in allsum],axis=0)
N=xs.shape[0]; print('rows',N)
def warp_reduce(v, order=(32,16,8,4,2,1)):
    v=v.copy()
    for d in order:
        v=np.float32(v+v[np.arange(64)^d])
    return v[0]
def part_sim(x,local='seq',worder=(32,16,8,4,2,1)):
    # returns 4 tile partials
    res=[]
    for t in range(4):
        parts=[]
        for w in range(2):
            ls=[]
            for l in range(64):
                vals=[np.float32(x[t*512+w*256+l*4+k]) for k in range(4)]
                sq=[np.float32(v*v) for v in vals]
                if local=='seq': s=np.float32(np.float32(np.float32(sq[0]+sq[1])+sq[2])+sq[3])
                elif local=='pair': s=np.float32(np.float32(sq[0]+sq[1])+np.float32(sq[2]+sq[3]))
                elif local=='rev': s=np.float32(np.float32(np.float32(sq[3]+sq[2])+sq[1])+sq[0])
                ls.append(s)
            parts.append(warp_reduce(np.array(ls,dtype=np.float32),worder))
        res.append(np.float32(parts[0]+parts[1]))
    return res
def sum4(p,order):
    if order=='lr': return np.float32(np.float32(np.float32(p[0]+p[1])+p[2])+p[3])
    if order=='pair': return np.float32(np.float32(p[0]+p[1])+np.float32(p[2]+p[3]))
    if order=='pair2': return np.float32(np.float32(p[0]+p[2])+np.float32(p[1]+p[3]))
    if order=='rl': return np.float32(np.float32(np.float32(p[3]+p[2])+p[1])+p[0])
orders=[(32,16,8,4,2,1),(1,2,4,8,16,32),(1,2,4,8,16,32)[::-1]]
for local in ['seq','pair','rev']:
    for wo in orders:
        for order in ['lr','pair','pair2','rl']:
            m=0
            for i in range(N):
                p=part_sim(xs[i],local,wo)
                s=sum4(p,order)
                if s.view(np.uint32)==sums[i].view(np.uint32): m+=1
            if m: print('local',local,'wo',wo,'order',order,'match',m,'/',N)

# debug row0
for i in [0]:
    p=part_sim(xs[i],'seq')
    print('DBG triton',hex(int(sums[i].view(np.uint32))),float(sums[i]),'sim_lr',hex(int(sum4(p,'lr').view(np.uint32))),float(sum4(p,'lr')))
    print('DBG x0',xs[i][:8], 'squares', (xs[i][:8]**2))
    print('DBG manual sum', float(np.sum(xs[i].astype(np.float64)**2)))
