"""Fast HC-only mono-vs-actual-base test (no MoE/Triton JIT)."""
import os,sys,ctypes,torch
sys.path.insert(0,'/workspace/q4mono')
import real_weights as rw, mono_engine as me
MODEL='/public/home/libaibai2/q4-release-dist/q4-release/q4home/qwen4_vllm/model_qwen4_exp'
dev=torch.device('cuda:0'); layer=int(os.environ.get('Q4_LAYER','40')); rank=int(os.environ.get('Q4_RANK','0'))
cases=os.environ.get('Q4_CASES','1:1,2:7,3:3,4:2')
cp=rw.Checkpoint(MODEL)
packed=(rw.pack_mtp_layer(cp,rank,tp=2,device=dev) if layer==40 else rw.pack_layer(cp,layer,rank,tp=2,device=dev)); hc=packed.hc_mlp
from vllm.models.qwen4_exp.amd.ops.hc import hc_combine_norm,hc_silu,hc_gate_mix
from vllm.models.qwen4_exp.amd.low_latency_gemm import _load_library
def splitk(x,w):
    lib=_load_library(); K=w.shape[1]; N=w.shape[0]; MM=x.shape[0]
    sp=ctypes.c_int(); kp=ctypes.c_int(); lib.q4_gemv_splitk_plan(K,N,ctypes.byref(sp),ctypes.byref(kp))
    scr=torch.empty((sp.value*16*N,),dtype=torch.float32,device=x.device); cnt=torch.zeros(((N+7)//8,),dtype=torch.int32,device=x.device)
    out=torch.empty((MM,N),dtype=x.dtype,device=x.device); st=ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    rc=lib.q4_gemv_bf16_nt_splitk_fused_cg(x.data_ptr(),w.data_ptr(),out.data_ptr(),scr.data_ptr(),cnt.data_ptr(),MM,K,N,st); assert rc==0
    torch.cuda.synchronize(); return out
def neq(a,b):
    return int((a.reshape(-1).view(torch.int16)!=b.reshape(-1).view(torch.int16)).sum())
hcw=me.HCWeights.__new__(me.HCWeights); hcw.norm=hc.norm; hcw.w_down=hc.w_down; hcw.w_up=hc.w_up
L=me.load_libs()['split']; fail=0
for cs in cases.split(','):
    M,seed=[int(x) for x in cs.split(':')]
    torch.manual_seed(1000+layer*100+M*10+seed)
    res=(torch.randn(M,8192,device=dev)*0.5).to(torch.bfloat16).contiguous(); attn=(torch.randn(M,2048,device=dev)*0.5).to(torch.bfloat16).contiguous(); inj=(torch.randn(M,4,device=dev)*0.2).to(torch.bfloat16).contiguous()
    ws=me.HCWorkspace(dev,M); hp=me.HP(); me._fill_hp(hp,res,attn,inj,hcw,ws); hp.M=M
    rc=int(L.q4_split_hc_launch(ctypes.byref(hp),me.stream_ptr())); torch.cuda.synchronize()
    ro_b,xn_b=hc_combine_norm(res,attn,inj,hc.norm,1e-6,4)
    down_b=splitk(xn_b,hc.w_down); lora_s=hc_silu(down_b[:,:256],4); torch.cuda.synchronize()
    up_b=splitk(lora_s,hc.w_up); bi_b=hc_gate_mix(xn_b,up_b,4); torch.cuda.synchronize()
    ns=[neq(ws.ro[:M],ro_b),neq(ws.xn[:M],xn_b),neq(ws.inj[:M],down_b[:,256:260]),neq(ws.lora[:M],lora_s),neq(ws.bi[:M],bi_b)]
    ok=all(v==0 for v in ns) and rc==0
    if not ok: fail+=1
    print(f"L{layer} R{rank} M{M} seed{seed} rc={rc} neq[ro,xn,inj,lora,bi]={ns} {'PASS' if ok else 'FAIL'}",flush=True)
print('HC_ONLY_FAIL' if fail else 'HC_ONLY_PASS',flush=True); cp.close()
