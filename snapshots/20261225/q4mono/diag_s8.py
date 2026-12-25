import torch,triton,triton.language as tl,numpy as np
HC_DIM=2048;HC=4;BLOCK_SIZE=512
@triton.jit
def kc(block_ptr,res_ptr,inj_ptr,out_ptr,s_ptr,stride_block,stride_res,stride_inj,
       HC_DIM:tl.constexpr,HC:tl.constexpr,EPS:tl.constexpr,BLOCK_SIZE:tl.constexpr):
    HC_PAD:tl.constexpr=triton.next_power_of_2(HC); NUM_TILES:tl.constexpr=triton.cdiv(HC_DIM,BLOCK_SIZE); NUM_TILES_PAD:tl.constexpr=triton.next_power_of_2(NUM_TILES)
    row=tl.program_id(0); stream=tl.program_id(1)
    offs_hc=tl.arange(0,HC_PAD); mask_hc=offs_hc<HC
    tile_ids=tl.arange(0,NUM_TILES_PAD); offs_inner=tile_ids[:,None]*BLOCK_SIZE+tl.arange(0,BLOCK_SIZE)[None,:]
    mask_inner=offs_inner<HC_DIM; offs=stream*HC_DIM+offs_inner
    res=tl.load(res_ptr+row*stride_res+offs,mask_inner,other=0.0)
    inj=tl.load(inj_ptr+row*stride_inj+offs_hc,mask_hc,other=0.0)
    block=tl.load(block_ptr+row*stride_block+offs_inner,mask_inner,other=0.0)
    inj=2.0*tl.sigmoid(inj.to(tl.float32)/HC); inj=tl.sum(tl.where(offs_hc==stream,inj,0.0))
    out=(res.to(tl.float32)+block.to(tl.float32)*inj).to(tl.bfloat16)
    tl.store(out_ptr+row*HC_DIM*HC+stream*HC_DIM+offs_inner,out,mask=mask_inner)
    outf=out.to(tl.float32)
    ss=tl.sum(tl.sum(outf*outf,axis=1),axis=0)
    tl.store(s_ptr+row*HC+stream,ss)
def tree16(v,b):
    odd=((v[b+15]+v[b+7])+(v[b+11]+v[b+3]))+((v[b+13]+v[b+5])+(v[b+9]+v[b+1]))
    even=((v[b+14]+v[b+6])+(v[b+10]+v[b+2]))+((v[b+12]+v[b+4])+(v[b+8]+v[b+0]))
    return odd+even
def warp64(v):
    r=[tree16(v,0),tree16(v,16),tree16(v,32),tree16(v,48)]
    return (r[3]+r[2])+(r[1]+r[0])
def sim(xflat,local='seq',order='seq'):
    ps=[]
    for t in range(4):
        v=np.zeros(64,np.float32)
        for lane in range(64):
            z=xflat[t*512+lane*8:t*512+lane*8+8]; sq=z*z
            if local=='seq':
                v[lane]=((((((sq[0]+sq[1])+sq[2])+sq[3])+sq[4])+sq[5])+sq[6])+sq[7]
            else:
                v[lane]=((sq[0]+sq[1])+(sq[2]+sq[3]))+((sq[4]+sq[5])+(sq[6]+sq[7]))
        ps.append(warp64(v))
    p0,p1,p2,p3=ps
    if order=='seq': return (((p0+p1)+p2)+p3)
    if order=='pair': return (p0+p1)+(p2+p3)
    if order=='pair2': return (p0+p2)+(p1+p3)
    if order=='rev': return p0+(p1+(p2+p3))
dev=torch.device('cuda:0'); M=4
torch.manual_seed(3109)
hidden=torch.randn(M,8192,device=dev,dtype=torch.bfloat16); prev=torch.randn(M,2048,device=dev,dtype=torch.bfloat16); inj=torch.randn(M,4,device=dev,dtype=torch.bfloat16)
out=hidden.new_empty(hidden.shape); ss=torch.empty(M,4,device=dev)
h=kc[(M,4)](prev,hidden,inj,out,ss,prev.stride(0),hidden.stride(0),inj.stride(0),HC_DIM=2048,HC=4,EPS=1e-6,BLOCK_SIZE=512)
torch.cuda.synchronize()
print('layout', [l.strip()[:180] for l in h.asm['ttgir'].splitlines() if '#blocked' in l and '=' in l][:4])
ref=ss.cpu().numpy(); allx=out.view(M,4,2048).float().cpu().numpy()
for local in ('seq','pair'):
  for order in ('seq','pair','pair2','rev'):
    n=0; first=None
    for i in range(M):
      for s in range(4):
        sv=sim(allx[i,s],local,order)
        if np.float32(sv).view(np.uint32)==np.float32(ref[i,s]).view(np.uint32): n+=1
        elif first is None: first=(i,s,hex(np.float32(ref[i,s]).view(np.uint32)),hex(np.float32(sv).view(np.uint32)))
    print(local,order,n,'/',M*4,'first',first)
