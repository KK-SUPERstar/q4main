import ctypes,torch,sys
sys.path.insert(0,'/workspace/q4mono')
from real_weights import Checkpoint,pack_hc
from vllm.models.qwen4_exp.amd.ops import hc as phc
import mono_engine as me
from torch.profiler import profile, ProfilerActivity
dev=torch.device('cuda:0'); cp=Checkpoint('/workspace/migrated/model_qwen4_exp'); hw=pack_hc(cp,'model.language_model.layers.0.mlp_hyper_connection',dev)
L=me.load_libs()['split']; ws=me.HCWorkspace(dev,4)
FAST='/public/home/libaibai2/q4-release-dist/q4-release/q4home/qwen4_vllm/venv310/lib/python3.10/site-packages/vllm/models/qwen4_exp/amd/lib/libq4hcgm_fast.so'
lib=ctypes.CDLL(FAST); fn=lib.q4_hc_up_gate_mix_silu_strided
fn.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]; fn.restype=ctypes.c_int
for M in (1,3):
  torch.manual_seed(5+M)
  hidden=torch.randn(M,8192,device=dev,dtype=torch.bfloat16); prev=torch.randn(M,2048,device=dev,dtype=torch.bfloat16); inj=torch.randn(M,4,device=dev,dtype=torch.bfloat16)
  down=torch.randn(M,272,device=dev,dtype=torch.bfloat16); xn=torch.randn(M,8192,device=dev,dtype=torch.bfloat16); out=torch.empty(M,2048,device=dev,dtype=torch.bfloat16)
  hp=me.HP(); me._fill_hp(hp,hidden,prev,inj,hw,ws); hp.M=M; hp.lora=down[:,:256].data_ptr(); hp.lora_ld=272; hp.injection=down[:,256:260].data_ptr()
  st=torch.cuda.current_stream().cuda_stream
  cases={
    'ours_s0': lambda: L.q4_hc_s0_launch(ctypes.byref(hp),st),
    'prod_combine': lambda: phc._hc_combine_norm(hidden,prev,inj,hw.norm,1e-6,4),
    'ours_s2': lambda: L.q4_hc_s2_launch(ctypes.byref(hp),st),
    'prod_up': lambda: fn(ctypes.c_void_p(down[:,:256].data_ptr()),272,ctypes.c_void_p(hw.w_up.data_ptr()),ctypes.c_void_p(xn.data_ptr()),ctypes.c_void_p(out.data_ptr()),M,256,4,2048,st),
  }
  for name,f in cases.items():
    for _ in range(10): f()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
      for _ in range(50): f()
      torch.cuda.synchronize()
    evs=[e for e in prof.events() if e.device_type is not None and str(e.device_type).endswith('CUDA')]
    # sum self cuda time for kernel events only (name not empty)
    tot=sum(getattr(e,'self_device_time_total',0) for e in prof.events() if getattr(e,'self_device_time_total',0)>0)
    names={}
    for e in prof.events():
      t=getattr(e,'self_device_time_total',0)
      if t>0: names[e.name]=names.get(e.name,0)+t
    print('M',M,name,'total_us/call',round(tot/50,2),'top',sorted(names.items(),key=lambda x:-x[1])[:2])
