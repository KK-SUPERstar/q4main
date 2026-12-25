import os,sys,ctypes,torch
sys.path.insert(0,'/workspace/q4mono')
os.environ.setdefault('Q4_MONO_SPLIT_LIB','/workspace/q4mono/prod_mono_1225/frozen_exact_l2/libq4layersplit_moex5.so')
os.environ.setdefault('Q4_GEMV_SPLITK','1'); os.environ.setdefault('Q4_GEMV_SPLITK_FUSED','1'); os.environ.setdefault('Q4_GEMV_SPLITK_CG','1')
import real_weights as rw, q4_mono_hybrid as hm
def prod_splitk(x,w):
    from vllm.models.qwen4_exp.amd.low_latency_gemm import _load_library
    lib=_load_library(); K=w.shape[1]; N=w.shape[0]; M=x.shape[0]
    split=ctypes.c_int(); kper=ctypes.c_int(); lib.q4_gemv_splitk_plan(K,N,ctypes.byref(split),ctypes.byref(kper))
    scratch=torch.empty((split.value*16*N,),dtype=torch.float32,device=x.device); counters=torch.zeros(((N+7)//8,),dtype=torch.int32,device=x.device)
    out=torch.empty((M,N),dtype=x.dtype,device=x.device); stream=ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
    rc=lib.q4_gemv_bf16_nt_splitk_fused_cg(x.data_ptr(),w.data_ptr(),out.data_ptr(),scratch.data_ptr(),counters.data_ptr(),M,K,N,stream); assert rc==0; torch.cuda.synchronize(); return out
def stats(name,a,b):
    a=a.detach().cpu().reshape(-1); b=b.detach().cpu().reshape(-1)
    eq=(a.view(torch.int16)==b.view(torch.int16)); neq=(~eq).nonzero().flatten()
    print(f'{name}: neq={neq.numel()}/{a.numel()}', end='')
    if neq.numel():
        idx=neq[:8].tolist(); print(' idx',idx,'got',[float(a[i]) for i in idx[:3]],'ref',[float(b[i]) for i in idx[:3]],end='')
    print(flush=True); return neq
MODEL='/public/home/libaibai2/q4-release-dist/q4-release/q4home/qwen4_vllm/model_qwen4_exp'
dev=torch.device('cuda:0'); rec=torch.load(sys.argv[1],map_location='cpu')
layer=int(rec['layer']); rank=int(rec['rank']); M=int(rec['M'])
cp=rw.Checkpoint(MODEL); packed=rw.pack_mtp_layer(cp,rank,tp=2,device=dev) if layer==40 else rw.pack_layer(cp,layer,rank,tp=2,device=dev)
m=packed.moe; hc=packed.hc_mlp
fake_mlp=type('F',(),{})(); fake_mlp.routed_experts=type('R',(),{'w13_weight':m.w13,'w2_weight':m.w2})(); fake_mlp.gate=type('G',(),{'weight':m.w_router})()
se=type('S',(),{})(); se.gate_up_proj=type('GU',(),{'weight':m.w13_s})(); se.down_proj=type('D',(),{'weight':m.w2_s})(); se.expert_gate=type('E',(),{'weight':m.wgate_s})()
fake_mlp._shared_experts=type('W',(),{'_layer':se})(); fake_mlp_wrapper=type('B',(),{'experts':fake_mlp})()
fake_hc=type('H',(),{})(); fake_hc.hc_norm=type('N',(),{'weight':hc.norm})(); fake_hc.input_mix_weight_down_block_inject=type('D',(),{'weight':hc.w_down})(); fake_hc.input_mix_weight_up=type('U',(),{'weight':hc.w_up})()
h=hm.HybridMoE(layer,fake_mlp_wrapper,fake_hc,dev,rank,max_m=4)
res=rec['res'].to(dev).contiguous(); attn=rec['attn'].to(dev).contiguous(); inj=rec['inj'].to(dev).contiguous()
ro,out,io=h.run(res,attn,inj); torch.cuda.synchronize()
from vllm.models.qwen4_exp.amd.ops.hc import hc_combine_norm,hc_silu,hc_gate_mix
ro_p,xn_p=hc_combine_norm(res,attn,inj,hc.norm,1e-6,4); torch.cuda.synchronize()
down_p=prod_splitk(xn_p,hc.w_down); lora_p=down_p[:,:256]
lora_s=hc_silu(lora_p,4); torch.cuda.synchronize()
print('layer',layer,'rank',rank,'M',M)
neq_lora=stats('lora_silu mono_vs_prod',h.hcm.lora[:M],lora_s)
gate_ref=prod_splitk(lora_s,hc.w_up); bi_ref=hc_gate_mix(xn_p,gate_ref,4); torch.cuda.synchronize()
stats('bi mono_vs_prod(prod_lora)',h.hcm.bi[:M],bi_ref)
gate_from_mono=prod_splitk(h.hcm.lora[:M],hc.w_up); bi_from_mono=hc_gate_mix(xn_p,gate_from_mono,4); torch.cuda.synchronize()
stats('bi mono_vs_prod(mono_lora)',h.hcm.bi[:M],bi_from_mono)
stats('gate prod_vs_mono_lora',gate_ref,gate_from_mono)
# examine first differing bi index
neq=(h.hcm.bi[:M].view(torch.int16)!=bi_ref.view(torch.int16)).nonzero()
if neq.numel():
    mm,j=neq[0].tolist(); print('first bi diff m,j',mm,j,'mono',float(h.hcm.bi[mm,j]),'ref',float(bi_ref[mm,j]))
    g4=gate_ref[mm].reshape(4,2048)[:,j].float(); x4=xn_p[mm].reshape(4,2048)[:,j].float()
    print('gate4 bits',[hex(int(v.view(torch.int32))) for v in g4],[float(v) for v in g4])
    print('xn4',[float(v) for v in x4])
    import torch as t
    for name,fn in [('torch_sigmoid',lambda g: t.sigmoid(g)),('1exp_neg',lambda g: 1.0/(1.0+t.exp(-g)))]:
        s=fn(g4)
        acc=t.tensor(0.0,device=dev)
        for si in range(4): acc=acc+s[si]*x4[si]
        outv=(acc*0.25).to(torch.bfloat16)
        print(name,'out',float(outv),'s bits',[hex(int(v.view(torch.int32))) for v in s])
    # compare gate from mono lora
    gm=gate_from_mono[mm].reshape(4,2048)[:,j].float()
    print('gate_mono4',[float(v) for v in gm],[hex(int(v.view(torch.int32))) for v in gm])
