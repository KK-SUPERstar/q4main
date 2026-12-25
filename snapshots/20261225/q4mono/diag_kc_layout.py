import torch,triton,triton.language as tl,numpy as np,re
HC_DIM=2048;HC=4;BLOCK_SIZE=512
@triton.jit
def kc(block_ptr,res_ptr,inj_ptr,w_ptr,out_ptr,y_ptr,r_ptr,s_ptr,
       stride_block,stride_res,stride_inj,stride_out,stride_y,
       HC_DIM:tl.constexpr,HC:tl.constexpr,W_SHARED:tl.constexpr,EPS:tl.constexpr,BLOCK_SIZE:tl.constexpr):
    HC_PAD:tl.constexpr=triton.next_power_of_2(HC); NUM_TILES:tl.constexpr=triton.cdiv(HC_DIM,BLOCK_SIZE)
    NUM_TILES_PAD:tl.constexpr=triton.next_power_of_2(NUM_TILES)
    row=tl.program_id(0); stream=tl.program_id(1)
    offs_hc=tl.arange(0,HC_PAD); mask_hc=offs_hc<HC
    tile_ids=tl.arange(0,NUM_TILES_PAD); offs_inner=tile_ids[:,None]*BLOCK_SIZE+tl.arange(0,BLOCK_SIZE)[None,:]
    mask_inner=offs_inner<HC_DIM; offs=stream*HC_DIM+offs_inner
    w_offs=offs_inner if W_SHARED else offs
    res=tl.load(res_ptr+row*stride_res+offs,mask_inner,other=0.0)
    inj=tl.load(inj_ptr+row*stride_inj+offs_hc,mask_hc,other=0.0)
    block=tl.load(block_ptr+row*stride_block+offs_inner,mask_inner,other=0.0)
    inj=2.0*tl.sigmoid(inj.to(tl.float32)/HC); inj=tl.sum(tl.where(offs_hc==stream,inj,0.0))
    out=(res.to(tl.float32)+block.to(tl.float32)*inj).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr+row*stride_out+offs,out,mask=mask_inner)
    outf=out.to(tl.float32)
    sum_sq=tl.sum(tl.sum(outf*outf,axis=1),axis=0)
    rrms=tl.rsqrt(sum_sq/HC_DIM+EPS)
    if stream==0:
        tl.store(s_ptr+row,sum_sq); tl.store(r_ptr+row,rrms)
    w=tl.load(w_ptr+w_offs,mask_inner,other=0.0)
    y=outf*rrms; y+=y*w.to(tl.float32)
    tl.store(y_ptr+row*stride_y+offs,y,mask=mask_inner)
dev=torch.device('cuda:0'); M=3
torch.manual_seed(3109)
hidden=torch.randn(M,8192,device=dev,dtype=torch.bfloat16); prev=torch.randn(M,2048,device=dev,dtype=torch.bfloat16); inj=torch.randn(M,4,device=dev,dtype=torch.bfloat16)
w=torch.randn(8192,device=dev,dtype=torch.bfloat16)
out=hidden.new_empty(hidden.shape); y=hidden.new_empty(hidden.shape); r=torch.empty(M,device=dev); s=torch.empty(M,device=dev)
h=kc[(M,4)](prev,hidden,inj,w,out,y,r,s,prev.stride(0),hidden.stride(0),inj.stride(0),out.stride(0),y.stride(0),HC_DIM=2048,HC=4,W_SHARED=False,EPS=1e-6,BLOCK_SIZE=512)
torch.cuda.synchronize()
print('ss',[hex(np.float32(v).view(np.uint32)) for v in s.cpu().numpy()])
print('rr',[hex(np.float32(v).view(np.uint32)) for v in r.cpu().numpy()])
ttgir=h.asm['ttgir']
for l in ttgir.splitlines():
    if '#blocked' in l and 'blocked' in l and '=' in l: print(l.strip()[:240])
