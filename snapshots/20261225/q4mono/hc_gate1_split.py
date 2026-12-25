import ctypes,torch,torch.nn.functional as F,sys
sys.path.insert(0,'/workspace/q4mono')
from real_weights import Checkpoint,pack_hc
from vllm.models.qwen4_exp.amd.ops import hc as phc
import mono_engine as me
HID,HC,HD,LORA,NDOWN=8192,4,2048,256,272
FAST_SO='/public/home/libaibai2/q4-release-dist/q4-release/q4home/qwen4_vllm/venv310/lib/python3.10/site-packages/vllm/models/qwen4_exp/amd/lib/libq4hcgm_fast.so'
dev=torch.device('cuda:0'); cp=Checkpoint('/workspace/migrated/model_qwen4_exp'); hw=pack_hc(cp,'model.language_model.layers.0.mlp_hyper_connection',dev)
lib=ctypes.CDLL(FAST_SO)
fn=lib.q4_hc_up_gate_mix_silu_strided
fn.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]; fn.restype=ctypes.c_int
ws=me.HCWorkspace(dev,4); L=me.load_libs()['split']
def cnt(a,b): return int((a.view(torch.int16)!=b.view(torch.int16)).sum().item())
tot={'ro':0,'xn':0,'lora':0,'inj':0,'bi':0}; worst={k:0 for k in tot}
for M in (1,2,3,4):
  for t in range(12):
    seed=100+M*1000+t; torch.manual_seed(seed)
    hidden=torch.randn(M,HID,device=dev,dtype=torch.bfloat16); prev=torch.randn(M,HD,device=dev,dtype=torch.bfloat16); inj=torch.randn(M,HC,device=dev,dtype=torch.bfloat16)
    ro_ref,xn_ref=phc._hc_combine_norm(hidden,prev,inj,hw.norm,1e-6,4)
    down_ref=F.linear(xn_ref,hw.w_down); inj_ref=down_ref[:,LORA:LORA+HC]
    # live production path: hc_up_gate_mix_silu_fast(raw down slice, stride 272)
    lv=down_ref[:,:LORA]; bi_ref=torch.empty(M,HD,device=dev,dtype=torch.bfloat16)
    rc=fn(ctypes.c_void_p(lv.data_ptr()),lv.stride(0),ctypes.c_void_p(hw.w_up.data_ptr()),ctypes.c_void_p(xn_ref.data_ptr()),ctypes.c_void_p(bi_ref.data_ptr()),M,LORA,HC,HD,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); assert rc==0
    hp=me.HP(); me._fill_hp(hp,hidden,prev,inj,hw,ws); hp.M=M
    assert L.q4_hc_s0_launch(ctypes.byref(hp),me.stream_ptr())==0
    down=F.linear(ws.xn[:M],hw.w_down); lora_raw=down[:,:LORA]
    hp.lora=lora_raw.data_ptr(); hp.lora_ld=int(lora_raw.stride(0)); hp.injection=down[:,256:260].data_ptr()
    assert L.q4_hc_s2_launch(ctypes.byref(hp),me.stream_ptr())==0; torch.cuda.synchronize()
    vals={'ro':cnt(ws.ro[:M],ro_ref),'xn':cnt(ws.xn[:M],xn_ref),'lora':0,'inj':cnt(down[:,256:260],inj_ref),'bi':cnt(ws.bi[:M],bi_ref)}
    for k,v in vals.items(): tot[k]+=v
    if any(vals.values()): print('FAIL',M,seed,vals)
print('TOTAL',tot)
