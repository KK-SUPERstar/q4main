import os,sys,ctypes,torch
sys.path.insert(0,'/workspace/q4mono')
os.environ.setdefault('Q4_MONO_SPLIT_LIB','/workspace/q4mono/prod_mono_1225/frozen_exact_l2/libq4layersplit_moex5.so')
os.environ.setdefault('Q4_GEMV_SPLITK','1'); os.environ.setdefault('Q4_GEMV_SPLITK_FUSED','1'); os.environ.setdefault('Q4_GEMV_SPLITK_CG','1')
import real_weights as rw, q4_mono_hybrid as hm

def stats(name,got,ref,show=5):
    a=got.detach().cpu().reshape(-1); b=ref.detach().cpu().reshape(-1)
    if a.numel()!=b.numel(): print(name,'SHAPE',tuple(got.shape),tuple(ref.shape)); return
    if a.dtype!=b.dtype: a=a.float(); b=b.float()
    eq=(a.view(torch.int16)==b.view(torch.int16)) if a.dtype==torch.bfloat16 else (a==b)
    neq=(~eq).nonzero().flatten()
    d=(a.float()-b.float()).abs()
    print(f'{name}: exact={float(eq.float().mean()):.6f} neq={neq.numel()} max_abs={float(d.max()):.6g} mean_abs={float(d.mean()):.6g}',end='')
    if neq.numel():
        for i in neq[:show].tolist():
            print(f' [{i} got={float(a[i].float()):.9g} ref={float(b[i].float()):.9g}]',end='')
    print(flush=True)

def prod_splitk(x,w):
    from vllm.models.qwen4_exp.amd.low_latency_gemm import _load_library
    lib=_load_library(); K=w.shape[1]; N=w.shape[0]; M=x.shape[0]
    split=ctypes.c_int(); kper=ctypes.c_int()
    rc=lib.q4_gemv_splitk_plan(K,N,ctypes.byref(split),ctypes.byref(kper)); assert rc==0
    scratch=torch.empty((split.value*16*N,),dtype=torch.float32,device=x.device)
    counters=torch.zeros(((N+7)//8,),dtype=torch.int32,device=x.device)
    out=torch.empty((M,N),dtype=x.dtype,device=x.device)
    stream=ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
    rc=lib.q4_gemv_bf16_nt_splitk_fused_cg(x.data_ptr(),w.data_ptr(),out.data_ptr(),scratch.data_ptr(),counters.data_ptr(),M,K,N,stream); assert rc==0,rc
    torch.cuda.synchronize(); return out,split.value,kper.value

MODEL=os.environ.get('Q4_MODEL','/public/home/libaibai2/q4-release-dist/q4-release/q4home/qwen4_vllm/model_qwen4_exp')
dev=torch.device('cuda:0')
rec=torch.load(sys.argv[1],map_location='cpu')
layer=int(rec['layer']); rank=int(rec['rank']); M=int(rec['M'])
cp=rw.Checkpoint(MODEL)
packed=rw.pack_mtp_layer(cp,rank,tp=2,device=dev) if layer==40 else rw.pack_layer(cp,layer,rank,tp=2,device=dev)
m=packed.moe; hc=packed.hc_mlp
fake_mlp=type('F',(),{})(); fake_mlp.routed_experts=type('R',(),{'w13_weight':m.w13,'w2_weight':m.w2})()
fake_mlp.gate=type('G',(),{'weight':m.w_router})()
se=type('S',(),{})(); se.gate_up_proj=type('GU',(),{'weight':m.w13_s})(); se.down_proj=type('D',(),{'weight':m.w2_s})(); se.expert_gate=type('E',(),{'weight':m.wgate_s})()
fake_mlp._shared_experts=type('W',(),{'_layer':se})()
fake_mlp_wrapper=type('B',(),{'experts':fake_mlp})()
fake_hc=type('H',(),{})(); fake_hc.hc_norm=type('N',(),{'weight':hc.norm})(); fake_hc.input_mix_weight_down_block_inject=type('D',(),{'weight':hc.w_down})(); fake_hc.input_mix_weight_up=type('U',(),{'weight':hc.w_up})()
h=hm.HybridMoE(layer,fake_mlp_wrapper,fake_hc,dev,rank,max_m=4)
res=rec['res'].to(dev).contiguous(); attn=rec['attn'].to(dev).contiguous(); inj=rec['inj'].to(dev).contiguous()
ro,out,inj_out=h.run(res,attn,inj); torch.cuda.synchronize()
print('OFFLINE',sys.argv[1],'layer',layer,'rank',rank,'M',M,flush=True)
print('--- offline mono vs live dump mono ---',flush=True)
stats('dump_ro',rec['ro'],h.hcm.ro[:M]); stats('dump_xn',rec['xn'],h.hcm.xn[:M]); stats('dump_inj',rec['inj_out'],h.hcm.inj[:M]); stats('dump_bi',rec['bi'],h.hcm.bi[:M]); stats('dump_lora_vs_offline',rec.get('lora',torch.zeros(1)),h.hcm.lora[:M])
from vllm.models.qwen4_exp.amd.ops.hc import hc_combine_norm,hc_silu
from vllm.models.qwen4_exp.amd.ops.hc_fused import hc_up_gate_mix
ro_p,xn_p=hc_combine_norm(res,attn,inj,hc.norm,1e-6,4); torch.cuda.synchronize()
print('--- offline mono vs prod eager ops ---',flush=True)
stats('hc_ro',h.hcm.ro[:M],ro_p); stats('hc_xn',h.hcm.xn[:M],xn_p)
down_p,split,kper=prod_splitk(xn_p,hc.w_down); lora_p=down_p[:,:256]; inj_p=down_p[:,256:260]
print('prod splitK down split',split,'kper',kper,'M',M,flush=True)
stats('hc_inj',h.hcm.inj[:M],inj_p)
lora_s=hc_silu(lora_p,4); torch.cuda.synchronize()
stats('hc_lora_silu',h.hcm.lora[:M],lora_s)
bits_m=h.hcm.lora[:M]; neq=(bits_m.view(torch.int16)!=lora_s.view(torch.int16)); idx=neq.nonzero()
if idx.numel():
    rows=idx[:,0].unique(); cols=idx[:,1]
    print('lora diff rows',rows.tolist(),'counts per row',[int((idx[:,0]==r).sum()) for r in rows.tolist()],'first cols',idx[:10].tolist(),flush=True)
    r0,c0=int(idx[0,0]),int(idx[0,1]); print('sample raw down',float(lora_p[r0,c0]),'mono lora',float(bits_m[r0,c0]),'prod silu',float(lora_s[r0,c0]),flush=True)
bi_p=hc_up_gate_mix(lora_s,hc.w_up,xn_p,4); torch.cuda.synchronize()
stats('hc_bi',h.hcm.bi[:M],bi_p)
if bi_p is not None:
    neq=(h.hcm.bi[:M].view(torch.int16)!=bi_p.view(torch.int16)); idx=neq.nonzero()
    if idx.numel(): print('bi diff idx',idx[:10].tolist(),flush=True)
# also compute prod using offline mono lora (to isolate S2) and with prod lora (to isolate S1)
try:
    bi_from_mono_lora=hc_up_gate_mix(h.hcm.lora[:M],hc.w_up,h.hcm.xn[:M],4); torch.cuda.synchronize()
    stats('bi_mono_kernel_vs_hc_up_gate_mix_on_same',h.hcm.bi[:M],bi_from_mono_lora)
except Exception as e: print('bi_isolation_err',e)
