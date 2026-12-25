import os, sys, ctypes, torch
sys.path.insert(0, '/workspace/q4mono')
import real_weights as rw, q4_mono_hybrid as hm
from vllm.models.qwen4_exp.amd.ops.hc import hc_combine_norm, hc_silu
from vllm.models.qwen4_exp.amd.ops.hc_fused import hc_up_gate_mix
from vllm.models.qwen4_exp.amd.low_latency_gemm import _load_library
dev=torch.device('cuda:0')
MODEL='/public/home/libaibai2/q4-release-dist/q4-release/q4home/qwen4_vllm/model_qwen4_exp'
layer=int(os.environ.get('Q4_LAYER','40')); rank=int(os.environ.get('Q4_RANK','0')); M=int(os.environ.get('Q4_M','3'))
cp=rw.Checkpoint(MODEL)
packed=(rw.pack_mtp_layer(cp,rank,tp=2,device=dev) if layer==40 else rw.pack_layer(cp,layer,rank,tp=2,device=dev))
m=packed.moe; hc=packed.hc_mlp
fake_mlp=type('F',(),{})(); fake_mlp.routed_experts=type('R',(),{'w13_weight':m.w13,'w2_weight':m.w2})(); fake_mlp.gate=type('G',(),{'weight':m.w_router})()
se=type('S',(),{})(); se.gate_up_proj=type('GU',(),{'weight':m.w13_s})(); se.down_proj=type('D',(),{'weight':m.w2_s})(); se.expert_gate=type('EG',(),{'weight':m.wgate_s})()
fake_mlp._shared_experts=type('W',(),{'_layer':se})()
fake_mlp_wrapper=type('B',(),{'experts':fake_mlp})()
fake_hc=type('H',(),{})(); fake_hc.hc_norm=type('N',(),{'weight':hc.norm})(); fake_hc.input_mix_weight_down_block_inject=type('DN',(),{'weight':hc.w_down})(); fake_hc.input_mix_weight_up=type('UP',(),{'weight':hc.w_up})()
h=hm.HybridMoE(layer,fake_mlp_wrapper,fake_hc,dev,rank,max_m=4)
torch.manual_seed(1234+layer*17+rank)
res=(torch.randn(M,8192,device=dev)*0.5).to(torch.bfloat16).contiguous()
attn=(torch.randn(M,2048,device=dev)*0.5).to(torch.bfloat16).contiguous()
inj=(torch.randn(M,4,device=dev)*0.2).to(torch.bfloat16).contiguous()
ro,out,io=h.run(res,attn,inj); torch.cuda.synchronize()
ro_p,xn_p=hc_combine_norm(res,attn,inj,hc.norm,1e-6,4); torch.cuda.synchronize()
def st(name,a,b):
 a=a.reshape(-1); b=b.reshape(-1)
 eq=(a.view(torch.int16)==b.view(torch.int16)); neq=int((~eq).sum())
 print(f'{name}: neq={neq}/{a.numel()} max_abs={float((a.float()-b.float()).abs().max()):.6g}', end='')
 if neq:
  i=int((~eq).nonzero()[0]); print(f' first={i} got={float(a[i])} ref={float(b[i])}')
 else: print()
st('hc_ro',h.hcm.ro[:M],ro_p); st('hc_xn',h.hcm.xn[:M],xn_p)
# production base actual: hc_decode_fused -> F.linear down
down_blas=torch.nn.functional.linear(xn_p,hc.w_down); torch.cuda.synchronize()
lora_blas=hc_silu(down_blas[:,:256],4).contiguous(); inj_blas=down_blas[:,256:260].contiguous()
bi_blas=hc_up_gate_mix(lora_blas,hc.w_up,xn_p,4); torch.cuda.synchronize()
# splitK CG down (old diag ref)
lib=_load_library(); K=hc.w_down.shape[1]; N=hc.w_down.shape[0]
split=ctypes.c_int(); kper=ctypes.c_int(); lib.q4_gemv_splitk_plan(K,N,ctypes.byref(split),ctypes.byref(kper))
scratch=torch.empty((split.value*16*N,),dtype=torch.float32,device=dev); counters=torch.zeros(((N+7)//8,),dtype=torch.int32,device=dev)
down_sk=torch.empty((M,N),dtype=torch.bfloat16,device=dev); stream=ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
rc=lib.q4_gemv_bf16_nt_splitk_fused_cg(xn_p.data_ptr(),hc.w_down.data_ptr(),down_sk.data_ptr(),scratch.data_ptr(),counters.data_ptr(),M,K,N,stream); torch.cuda.synchronize(); assert rc==0
st('down_blas_vs_splitk',down_blas,down_sk)
st('mono_inj_vs_blas',h.hcm.inj[:M],inj_blas)
st('mono_inj_vs_splitk',h.hcm.inj[:M],down_sk[:,256:260])
st('mono_lora_vs_blas',h.hcm.lora[:M],lora_blas)
st('mono_bi_vs_blas',h.hcm.bi[:M],bi_blas)
st('bi_after_blas_lora_vs_mono',hc_up_gate_mix(lora_blas,hc.w_up,xn_p,4),h.hcm.bi[:M])
# also try blas lora but splitk injection? not needed
print('DONE hc blas', 'split', split.value, 'kper', kper.value)
cp.close()
