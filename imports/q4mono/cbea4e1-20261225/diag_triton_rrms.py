import sys, torch, triton, triton.language as tl
from decimal import Decimal
sys.path.insert(0,'/workspace/q4mono')
from real_weights import Checkpoint, pack_hc
from vllm.models.qwen4_exp.amd.ops import hc as phc

@triton.jit
def k(block_ptr,res_ptr,inj_ptr,w_ptr,out_ptr,y_ptr,rrms_ptr,
      stride_block,stride_res,stride_inj,stride_out,stride_y,
      HC_DIM:tl.constexpr,HC:tl.constexpr,W_SHARED:tl.constexpr,EPS:tl.constexpr,BLOCK_SIZE:tl.constexpr):
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)
    NUM_TILES: tl.constexpr = triton.cdiv(HC_DIM, BLOCK_SIZE)
    NUM_TILES_PAD: tl.constexpr = triton.next_power_of_2(NUM_TILES)
    row=tl.program_id(0); stream=tl.program_id(1)
    offs_hc=tl.arange(0,HC_PAD); mask_hc=offs_hc<HC
    tile_ids=tl.arange(0,NUM_TILES_PAD)
    offs_inner=tile_ids[:,None]*BLOCK_SIZE+tl.arange(0,BLOCK_SIZE)[None,:]
    mask_inner=offs_inner<HC_DIM
    offs=stream*HC_DIM+offs_inner
    w_offs=offs_inner if W_SHARED else offs
    res=tl.load(res_ptr+row*stride_res+offs,mask_inner,other=0.0)
    inj=tl.load(inj_ptr+row*stride_inj+offs_hc,mask_hc,other=0.0)
    block=tl.load(block_ptr+row*stride_block+offs_inner,mask_inner,other=0.0)
    inj=2.0*tl.sigmoid(inj.to(tl.float32)/HC)
    inj=tl.sum(tl.where(offs_hc==stream,inj,0.0))
    out=(res.to(tl.float32)+block.to(tl.float32)*inj).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr+row*stride_out+offs,out,mask=mask_inner)
    out=out.to(tl.float32)
    sum_sq=tl.sum(tl.sum(out*out,axis=1),axis=0)
    rrms=tl.rsqrt(sum_sq/HC_DIM+EPS)
    tl.store(rrms_ptr+row*HC+stream,rrms)
    w=tl.load(w_ptr+w_offs,mask_inner,other=0.0)
    y=out*rrms; y+=y*w.to(tl.float32)
    tl.store(y_ptr+row*stride_y+offs,y,mask_inner)

dev=torch.device('cuda:0')
cp=Checkpoint('/workspace/migrated/model_qwen4_exp'); hw=pack_hc(cp,'model.language_model.layers.0.mlp_hyper_connection',dev)
for M,seed,name in [(3,3109,'a'),(4,4102,'b')]:
    torch.manual_seed(seed)
    hidden=torch.randn(M,8192,device=dev,dtype=torch.bfloat16)
    prev=torch.randn(M,2048,device=dev,dtype=torch.bfloat16)
    inj=torch.randn(M,4,device=dev,dtype=torch.bfloat16)
    out=hidden.new_empty(hidden.shape); y=hidden.new_empty(hidden.shape)
    rr=torch.empty(M,4,device=dev,dtype=torch.float32)
    k[(M,4)](prev,hidden,inj,hw.norm,out,y,rr,prev.stride(0),hidden.stride(0),inj.stride(0),out.stride(0),y.stride(0),
             HC_DIM=2048,HC=4,W_SHARED=hw.norm.numel()==2048,EPS=1e-6,BLOCK_SIZE=512)
    torch.cuda.synchronize()
    xs=out.view(M,4,2048).float().cpu().numpy()
    print('CASE',name,'M',M,'seed',seed)
    for m in range(M):
        for s in range(4):
            x=xs[m,s]
            # candidate sequential per-lane8 + xor tree + tile orders
            tiles=x.reshape(4,512)
            lane_sums=[]
            for t in range(4):
                # [64,8]
                lane_sums.append([sum([float(tiles[t,l*8+j])*float(tiles[t,l*8+j]) for j in range(8)]) for l in range(64)])
            # use numpy float32 sequential sum instead
            import numpy as np
            tile_parts=[]
            for t in range(4):
                lsum=np.zeros(64,dtype=np.float32)
                for l in range(64):
                    acc=np.float32(0)
                    for j in range(8):
                        v=np.float32(tiles[t,l*8+j]); acc=np.float32(acc + np.float32(v*v))
                    lsum[l]=acc
                # xor tree depths 32,16,8,4,2,1
                v=lsum.copy()
                for d in [32,16,8,4,2,1]:
                    idx=np.arange(64)^d
                    v=np.float32(v + v[idx])
                tile_parts.append(v[0])
            ss_lr=np.float32(np.float32(np.float32(tile_parts[0]+tile_parts[1])+tile_parts[2])+tile_parts[3])
            ss_pw=np.float32(np.float32(tile_parts[0]+tile_parts[1])+np.float32(tile_parts[2]+tile_parts[3]))
            def rr_of(ss): return np.float32(1.0/np.sqrt(np.float32(np.float32(ss/np.float32(2048))+np.float32(1e-6))))
            tr=rr[m,s].item()
            print(f' row{m} s{s} triton_rrms={tr:.9g} {tr.hex()} ss_lr_rrms={rr_of(ss_lr):.9g} {float(rr_of(ss_lr)).hex()} ss_pw={rr_of(ss_pw):.9g}')
