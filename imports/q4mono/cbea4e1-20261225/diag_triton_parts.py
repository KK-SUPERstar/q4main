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
    parts=tl.sum(out*out,axis=1)
    tl.store(parts_ptr+(row*HC+stream)*4+tile_ids,parts)
    ss=tl.sum(parts,axis=0)
    tl.store(sum_ptr+row*HC+stream,ss)
dev=torch.device('cuda:0')
cp=Checkpoint('/workspace/migrated/model_qwen4_exp'); hw=pack_hc(cp,'model.language_model.layers.0.mlp_hyper_connection',dev)
for M,seed in [(3,3109),(4,4102)]:
    torch.manual_seed(seed)
    hidden=torch.randn(M,8192,device=dev,dtype=torch.bfloat16); prev=torch.randn(M,2048,device=dev,dtype=torch.bfloat16); inj=torch.randn(M,4,device=dev,dtype=torch.bfloat16)
    out=hidden.new_empty(hidden.shape); parts=torch.empty(M,4,4,device=dev,dtype=torch.float32); sums=torch.empty(M,4,device=dev,dtype=torch.float32)
    k[(M,4)](prev,hidden,inj,out,parts,sums,prev.stride(0),hidden.stride(0),inj.stride(0),out.stride(0),HC_DIM=2048,HC=4,BLOCK_SIZE=512)
    torch.cuda.synchronize()
    print('CASE M',M,'seed',seed)
    xs=out.view(M,4,2048).float().cpu().numpy()
    for r in range(2):
        for s in range(4):
            x=xs[r,s]
            # our tile partials numpy
            tp=[]
            for t in range(4):
                lsum=np.zeros(64,dtype=np.float32)
                for l in range(64):
                    acc=np.float32(0)
                    for j in range(8):
                        v=np.float32(x[t*512+l*8+j]); acc=np.float32(acc+np.float32(v*v))
                    lsum[l]=acc
                v=lsum.copy()
                for d in [32,16,8,4,2,1]:
                    idx=np.arange(64)^d; v=np.float32(v+v[idx])
                tp.append(v[0])
            tp_tr=parts[r,s].cpu().numpy()
            print('row',r,'s',s,'triton_parts', [hex(int(x.view(np.uint32))) for x in tp_tr], 'mine', [hex(int(np.float32(x).view(np.uint32))) for x in tp], 'sum_triton', hex(int(sums[r,s].cpu().numpy().view(np.uint32))), 'mine_seq', hex(int(np.float32(np.float32(np.float32(tp[0]+tp[1])+tp[2])+tp[3]).view(np.uint32))), 'pw', hex(int(np.float32(np.float32(tp[0]+tp[1])+np.float32(tp[2]+tp[3])).view(np.uint32))))
