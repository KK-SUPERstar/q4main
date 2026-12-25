import sys,torch,triton,triton.language as tl,numpy as np
sys.path.insert(0,'/workspace/q4mono')
from real_weights import Checkpoint,pack_hc
from vllm.models.qwen4_exp.amd.ops import hc as phc
HID,HC,HD=8192,4,2048
@triton.jit
def kc(block_ptr,res_ptr,inj_ptr,w_ptr,out_ptr,yf_ptr,rr_ptr,
       stride_block,stride_res,stride_inj,stride_out,
       HC_DIM:tl.constexpr,HC:tl.constexpr,W_SHARED:tl.constexpr,EPS:tl.constexpr,BLOCK_SIZE:tl.constexpr):
    row=tl.program_id(0); stream=tl.program_id(1)
    HC_PAD:tl.constexpr=triton.next_power_of_2(HC); NUM_TILES:tl.constexpr=triton.cdiv(HC_DIM,BLOCK_SIZE)
    NUM_TILES_PAD:tl.constexpr=triton.next_power_of_2(NUM_TILES)
    offs_hc=tl.arange(0,HC_PAD); mask_hc=offs_hc<HC
    tile_ids=tl.arange(0,NUM_TILES_PAD)
    offs_inner=tile_ids[:,None]*BLOCK_SIZE+tl.arange(0,BLOCK_SIZE)[None,:]
    mask_inner=offs_inner<HC_DIM
    offs=stream*HC_DIM+offs_inner; w_offs=offs_inner if W_SHARED else offs
    res=tl.load(res_ptr+row*stride_res+offs,mask_inner,other=0.0)
    inj=tl.load(inj_ptr+row*stride_inj+offs_hc,mask_hc,other=0.0)
    block=tl.load(block_ptr+row*stride_block+offs_inner,mask_inner,other=0.0)
    inj=2.0*tl.sigmoid(inj.to(tl.float32)/HC)
    inj=tl.sum(tl.where(offs_hc==stream,inj,0.0))
    out=(res.to(tl.float32)+block.to(tl.float32)*inj).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr+row*stride_out+offs,out,mask=mask_inner)
    outf=out.to(tl.float32)
    sum_sq=tl.sum(tl.sum(outf*outf,axis=1),axis=0)
    rrms=tl.rsqrt(sum_sq/HC_DIM+EPS)
    if stream==0: tl.store(rr_ptr+row,rrms)
    w=tl.load(w_ptr+w_offs,mask_inner,other=0.0)
    y=outf*rrms
    y+=y*w.to(tl.float32)
    if stream==0: tl.store(yf_ptr+row*HC_DIM+offs_inner,y,mask=mask_inner)
torch.manual_seed(3109); M=3; dev=torch.device('cuda:0')
hidden=torch.randn(M,HID,device=dev,dtype=torch.bfloat16); prev=torch.randn(M,HD,device=dev,dtype=torch.bfloat16); inj=torch.randn(M,HC,device=dev,dtype=torch.bfloat16)
cp=Checkpoint('/workspace/migrated/model_qwen4_exp'); hw=pack_hc(cp,'model.language_model.layers.0.mlp_hyper_connection',dev)
print('norm shape',hw.norm.shape)
ro_ref,xn_ref=phc._hc_combine_norm(hidden,prev,inj,hw.norm,1e-6,4)
out=hidden.new_empty(hidden.shape); yf=torch.empty(M,HC*HD,device=dev,dtype=torch.float32); rr=torch.empty(M,device=dev,dtype=torch.float32)
# need y store separate pointer but kernel uses y_ptr arg? I forgot y_ptr param; fix below

W_SHARED=hw.norm.numel()==2048
kc[(M,4)](prev,hidden,inj,hw.norm,out,yf,rr,prev.stride(0),hidden.stride(0),inj.stride(0),out.stride(0),HC_DIM=2048,HC=4,W_SHARED=W_SHARED,EPS=1e-6,BLOCK_SIZE=512)
torch.cuda.synchronize()
print('W_SHARED',W_SHARED)
print('rr row1',hex(np.float32(rr[1].item()).view(np.uint32)),rr[1].item())
col=1060
print('yf',hex(np.float32(yf[1,col].item()).view(np.uint32)),yf[1,col].item())
print('xn_ref',xn_ref[1,col].item(),hex(np.float32(xn_ref[1,col].float().item()).view(np.uint32)))
print('ro_match',torch.equal(out,ro_ref),'xn_match',torch.equal(xn_ref,out)) # ignore
