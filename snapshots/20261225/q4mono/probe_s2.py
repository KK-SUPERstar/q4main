import os,sys,ctypes,torch
sys.path.insert(0,'/workspace/q4mono')
os.environ.setdefault('Q4_GEMV_SPLITK','1'); os.environ.setdefault('Q4_GEMV_SPLITK_FUSED','1'); os.environ.setdefault('Q4_GEMV_SPLITK_CG','1')
import real_weights as rw
def prod_splitk(x,w):
    from vllm.models.qwen4_exp.amd.low_latency_gemm import _load_library
    lib=_load_library(); K=w.shape[1]; N=w.shape[0]; M=x.shape[0]
    split=ctypes.c_int(); kper=ctypes.c_int(); lib.q4_gemv_splitk_plan(K,N,ctypes.byref(split),ctypes.byref(kper))
    scratch=torch.empty((split.value*16*N,),dtype=torch.float32,device=x.device); counters=torch.zeros(((N+7)//8,),dtype=torch.int32,device=x.device)
    out=torch.empty((M,N),dtype=x.dtype,device=x.device); stream=ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
    rc=lib.q4_gemv_bf16_nt_splitk_fused_cg(x.data_ptr(),w.data_ptr(),out.data_ptr(),scratch.data_ptr(),counters.data_ptr(),M,K,N,stream); assert rc==0; torch.cuda.synchronize(); return out
def stats(name,a,b):
    a=a.detach().cpu().reshape(-1); b=b.detach().cpu().reshape(-1)
    if a.dtype!=b.dtype: a=a.float(); b=b.float()
    eq=(a.view(torch.int16)==b.view(torch.int16)) if a.dtype==torch.bfloat16 else (a.view(torch.int32)==b.view(torch.int32))
    neq=(~eq).nonzero().flatten(); print(f'{name}: neq={neq.numel()}/{a.numel()}')
dev=torch.device('cuda:0'); rec=torch.load(sys.argv[1],map_location='cpu'); libpath=sys.argv[2]
layer=int(rec['layer']); rank=int(rec['rank']); M=int(rec['M'])
cp=rw.Checkpoint('/public/home/libaibai2/q4-release-dist/q4-release/q4home/qwen4_vllm/model_qwen4_exp'); packed=rw.pack_mtp_layer(cp,rank,tp=2,device=dev) if layer==40 else rw.pack_layer(cp,layer,rank,tp=2,device=dev)
hc=packed.hc_mlp
from vllm.models.qwen4_exp.amd.ops.hc import hc_combine_norm,hc_silu,hc_gate_mix
res=rec['res'].to(dev).contiguous(); attn=rec['attn'].to(dev).contiguous(); inj=rec['inj'].to(dev).contiguous()
ro_p,xn_p=hc_combine_norm(res,attn,inj,hc.norm,1e-6,4); torch.cuda.synchronize()
down_p=prod_splitk(xn_p,hc.w_down); lora_s=hc_silu(down_p[:,:256],4).contiguous(); torch.cuda.synchronize()
gate_ref=prod_splitk(lora_s,hc.w_up); bi_ref=hc_gate_mix(xn_p,gate_ref,4); torch.cuda.synchronize()
lib=ctypes.CDLL(libpath); lib.probe_s2.argtypes=[ctypes.c_void_p]*8+[ctypes.c_int,ctypes.c_void_p]
gate=torch.empty((M,4,2048),device=dev,dtype=torch.float32); sig=torch.empty_like(gate); bi=torch.empty((M,2048),device=dev,dtype=torch.bfloat16); term=torch.empty_like(gate); sums=torch.empty((M,2048),device=dev,dtype=torch.float32)
lib.probe_s2(lora_s.data_ptr(),hc.w_up.data_ptr(),xn_p.data_ptr(),gate.data_ptr(),sig.data_ptr(),bi.data_ptr(),term.data_ptr(),sums.data_ptr(),M,torch.cuda.current_stream(dev).cuda_stream); torch.cuda.synchronize()
print('LIB',libpath,'layer',layer,'rank',rank,'M',M)
stats('gate_s2_vs_prod',gate,gate_ref.float().reshape(M,4,2048)); stats('bi_s2_vs_prod',bi,bi_ref); stats('bi_s2_vs_dumplive_mono',bi,rec['bi'])
m1,j1=1,172
if M>1:
    print('g4',[float(x) for x in gate[m1,:,j1]],'sig4 bits',[hex(int(x)) for x in sig[m1,:,j1].view(torch.int32)])
    print('term4 bits',[hex(int(x)) for x in term[m1,:,j1].view(torch.int32)],'terms',[float(x) for x in term[m1,:,j1]])
    print('sum bits',hex(int(sums[m1,j1].view(torch.int32))),'sum',float(sums[m1,j1]))
    print('xn4 bits',[hex(int(x)) for x in xn_p[m1].reshape(4,2048)[:,j1].view(torch.int16)])
