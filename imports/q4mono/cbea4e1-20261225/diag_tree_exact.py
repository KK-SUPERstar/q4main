import torch, numpy as np, triton, triton.language as tl
HC_DIM=2048; HC=4; BLOCK_SIZE=512

@triton.jit
def k(x_ptr,o_ptr,BLOCK:tl.constexpr):
    pid=tl.program_id(0)
    ii=tl.arange(0,4)[:,None]*BLOCK+tl.arange(0,BLOCK)[None,:]
    x=tl.load(x_ptr+pid*2048+ii)
    s=tl.sum(tl.sum(x*x,axis=1),axis=0)
    tl.store(o_ptr+pid,s)

def tree16(v, base):
    # v indices 0..15 relative to base
    # odd sum = ((v15+v7)+(v11+v3)) + ((v13+v5)+(v9+v1))
    odd = ((v[base+15]+v[base+7])+(v[base+11]+v[base+3])) + ((v[base+13]+v[base+5])+(v[base+9]+v[base+1]))
    even= ((v[base+14]+v[base+6])+(v[base+10]+v[base+2])) + ((v[base+12]+v[base+4])+(v[base+8]+v[base+0]))
    return odd+even

def warp64(v): # v array 64 fp32
    r=[tree16(v,0),tree16(v,16),tree16(v,32),tree16(v,48)]
    return (r[3]+r[2])+(r[1]+r[0])

def sim_row(xflat): # xflat shape [2048] float32
    # build per warp per group local sums; threads tid 0..255
    vals=np.zeros(8,np.float32) # index as smem s0..s7
    g0=np.zeros((2,2,64),np.float32) # wr,wc,lane
    g1=np.zeros((2,2,64),np.float32)
    for tid in range(256):
        wr=(tid>>7)&1; wc=(tid>>6)&1; lane=tid&63
        col=wc*256+lane*4
        for tgt,grp in ((wr,g0),(wr+2,g1)):
            base=tgt*512+col
            z=xflat[base:base+4].astype(np.float32)
            sq=z*z
            s=((sq[0]+sq[1])+sq[2])+sq[3]
            grp[wr,wc,lane]=s
    for wr in range(2):
        for wc in range(2):
            vals[wr*2+wc]=warp64(g0[wr,wc])
            vals[4+wr*2+wc]=warp64(g1[wr,wc])
    s0,s1,s2,s3,s4,s5,s6,s7=vals
    return ((s0+s1)+(s4+s5))+((s2+s3)+(s6+s7))

cases=[(3,3109),(4,4102),(4,4100),(4,4101),(4,4103)]+[(2,1000+i) for i in range(5)]
xs=[]; refs=[]
for M,seed in cases:
    torch.manual_seed(seed)
    # mimic production: residual [M,8192], block [M,2048] float32 random bf16
    res=torch.randn(M,8192,device='cuda',dtype=torch.bfloat16)
    block=torch.randn(M,2048,device='cuda',dtype=torch.bfloat16)
    # simulate out with random inj per stream similar? use bf16 result random enough
    out=(res.float()+block.float().repeat(1,4)*0.5).to(torch.bfloat16)
    for row in range(M):
        for s in range(4):
            xflat=out[row,s*2048:(s+1)*2048].float().contiguous()
            o=torch.empty(1,device='cuda',dtype=torch.float32)
            k[(1,)](xflat,o,BLOCK=BLOCK_SIZE)
            ref=float(o.cpu().numpy()[0]); sim=float(sim_row(xflat.cpu().numpy()))
            xs.append(xflat.cpu().numpy().copy()); refs.append(o.cpu().numpy()[0])
            m = (np.float32(sim).view(np.uint32)==np.float32(ref).view(np.uint32))
            print('M',M,'seed',seed,'row',row,'s',s,'match',m,'ref',hex(np.float32(ref).view(np.uint32)),'sim',hex(np.float32(sim).view(np.uint32)))
