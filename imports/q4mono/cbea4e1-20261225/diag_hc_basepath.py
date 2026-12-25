"""Compare mono HC segment against ACTUAL base1220 production HC path.
Base HC path (Q4_HC_HIP_CANDIDATE unset, Q4_HC_DOWN=0, Q4_HC_NT=0):
  hc_combine_norm -> proj_down (splitK CG) -> hc_silu(inj split)
  -> proj_up (splitK CG) -> hc_gate_mix(Triton)
"""
import os, sys, ctypes, torch
sys.path.insert(0, '/workspace/q4mono')
os.environ.setdefault('Q4_MONO_SPLIT_LIB', '/workspace/q4mono/prod_mono_1225/frozen_exact_l1/libq4layersplit_moex4.so')
os.environ.setdefault('Q4_GEMV_SPLITK','1'); os.environ.setdefault('Q4_GEMV_SPLITK_FUSED','1'); os.environ.setdefault('Q4_GEMV_SPLITK_CG','1')
import real_weights as rw, q4_mono_hybrid as hm

def stats(name, got, ref):
    a=got.reshape(-1); b=ref.reshape(-1)
    if a.numel()!=b.numel(): print(f'{name}: SHAPE got={tuple(got.shape)} ref={tuple(ref.shape)}'); return
    eq=(a.view(torch.int16)==b.view(torch.int16)) if got.dtype==torch.bfloat16 else (a==b)
    neq=(~eq).nonzero(as_tuple=False); d=(got.float()-ref.float()).abs()
    print(f'{name}: exact={float(eq.float().mean()):.6f} neq={int((~eq).sum())}/{a.numel()} max_abs={float(d.max()):.6g}', end='')
    if neq.numel():
        i=int(neq[0]); print(f' first={i} got={float(a[i].float()):.9g} ref={float(b[i].float()):.9g} ulp={int(a[i].view(torch.int16))-int(b[i].view(torch.int16)) if got.dtype==torch.bfloat16 else 0}')
    else: print(' first=none')

def splitk(x, w):
    from vllm.models.qwen4_exp.amd.low_latency_gemm import _load_library
    lib=_load_library(); K=w.shape[1]; N=w.shape[0]; M=x.shape[0]
    split=ctypes.c_int(); kper=ctypes.c_int()
    rc=lib.q4_gemv_splitk_plan(K,N,ctypes.byref(split),ctypes.byref(kper)); assert rc==0
    scratch=torch.empty((split.value*16*N,),dtype=torch.float32,device=x.device)
    counters=torch.zeros(((N+7)//8,),dtype=torch.int32,device=x.device)
    out=torch.empty((M,N),dtype=x.dtype,device=x.device)
    st=ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
    rc=lib.q4_gemv_bf16_nt_splitk_fused_cg(x.data_ptr(),w.data_ptr(),out.data_ptr(),scratch.data_ptr(),counters.data_ptr(),M,K,N,st); assert rc==0,rc
    torch.cuda.synchronize()
    return out, split.value, kper.value

MODEL=os.environ.get('Q4_MODEL','/public/home/libaibai2/q4-release-dist/q4-release/q4home/qwen4_vllm/model_qwen4_exp')
dev=torch.device('cuda:0')
cp=rw.Checkpoint(MODEL); layer=int(os.environ.get('Q4_LAYER','40')); rank=int(os.environ.get('Q4_RANK','0')); M=int(os.environ.get('Q4_M','3')); seed=int(os.environ.get('Q4_SEED','3'))
packed=(rw.pack_mtp_layer(cp,rank,tp=2,device=dev) if layer==40 else rw.pack_layer(cp,layer,rank,tp=2,device=dev)); m=packed.moe
fake_mlp=type('FakeMoERunner',(),{})()
fake_mlp.routed_experts=type('FakeRouted',(),{'w13_weight':m.w13,'w2_weight':m.w2})()
fake_mlp.gate=type('FakeGate',(),{'weight':m.w_router})()
se=type('FakeShared',(),{})(); se.gate_up_proj=type('FakeGateUp',(),{'weight':m.w13_s})(); se.down_proj=type('FakeDown',(),{'weight':m.w2_s})(); se.expert_gate=type('FakeExpertGate',(),{'weight':m.wgate_s})()
fake_mlp._shared_experts=type('FakeWrap',(),{'_layer':se})()
fake_mlp_wrapper=type('FakeSparseBlock',(),{'experts':fake_mlp})()
hc=packed.hc_mlp
fake_hc=type('FakeHC',(),{})(); fake_hc.hc_norm=type('FakeNorm',(),{'weight':hc.norm})(); fake_hc.input_mix_weight_down_block_inject=type('FakeDown',(),{'weight':hc.w_down})(); fake_hc.input_mix_weight_up=type('FakeUp',(),{'weight':hc.w_up})()
h=hm.HybridMoE(layer,fake_mlp_wrapper,fake_hc,dev,rank,max_m=4)
torch.manual_seed(1000+layer*100+M*10+seed)
res=(torch.randn(M,8192,device=dev)*0.5).to(torch.bfloat16).contiguous()
attn=(torch.randn(M,2048,device=dev)*0.5).to(torch.bfloat16).contiguous()
inj=(torch.randn(M,4,device=dev)*0.2).to(torch.bfloat16).contiguous()
ro,out,inj_out=h.run(res,attn,inj); torch.cuda.synchronize()
print('mono rc',h._last_rc,'calls',h._calls,flush=True)

from vllm.models.qwen4_exp.amd.ops.hc import hc_combine_norm, hc_silu, hc_gate_mix
ro_b,xn_b=hc_combine_norm(res,attn,inj,hc.norm,1e-6,4); torch.cuda.synchronize()
stats('hc_ro_base_vs_mono',h.hcm.ro[:M],ro_b)
stats('hc_xn_base_vs_mono',h.hcm.xn[:M],xn_b)
down_b,ds,dk=splitk(xn_b,hc.w_down); print('down split',ds,'kper',dk)
stats('hc_inj_base_vs_mono',h.hcm.inj[:M],down_b[:,256:260])
stats('hc_lora_raw_base_vs_mono_silu',h.hcm.lora[:M],hc_silu(down_b[:,:256],4))
lora_s=hc_silu(down_b[:,:256],4); torch.cuda.synchronize()
gate_b,us,uk=splitk(lora_s,hc.w_up); print('up split',us,'kper',uk)
bi_b=hc_gate_mix(xn_b,gate_b,4); torch.cuda.synchronize()
stats('hc_bi_base_vs_mono',h.hcm.bi[:M],bi_b)
stats('hc_ro_tuple_base_vs_mono',ro,ro_b)
stats('hc_inj_tuple_base_vs_mono',inj_out,down_b[:,256:260])
cp.close()
