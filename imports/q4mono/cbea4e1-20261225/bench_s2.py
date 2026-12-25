import ctypes,torch,sys,time
sys.path.insert(0,'/workspace/q4mono')
from real_weights import Checkpoint,pack_hc
import mono_engine as me
dev=torch.device('cuda:0'); cp=Checkpoint('/workspace/migrated/model_qwen4_exp'); hw=pack_hc(cp,'model.language_model.layers.0.mlp_hyper_connection',dev)
L=me.load_libs()['split']; ws=me.HCWorkspace(dev,4)
FAST='/public/home/libaibai2/q4-release-dist/q4-release/q4home/qwen4_vllm/venv310/lib/python3.10/site-packages/vllm/models/qwen4_exp/amd/lib/libq4hcgm_fast.so'
lib=ctypes.CDLL(FAST); fn=lib.q4_hc_up_gate_mix_silu_strided
fn.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]; fn.restype=ctypes.c_int
for M in (1,2,3,4):
  torch.manual_seed(5+M)
  down=torch.randn(M,272,device=dev,dtype=torch.bfloat16); xn=torch.randn(M,8192,device=dev,dtype=torch.bfloat16); out=torch.empty(M,2048,device=dev,dtype=torch.bfloat16)
  hp=me.HP(); me._fill_hp(hp,xn,None,None,hw,ws); hp.M=M; hp.lora=down[:,:256].data_ptr(); hp.lora_ld=272; hp.injection=down[:,256:260].data_ptr()
  st=torch.cuda.current_stream().cuda_stream
  def ours(): L.q4_hc_s2_launch(ctypes.byref(hp),st)
  def prod(): fn(ctypes.c_void_p(down[:,:256].data_ptr()),272,ctypes.c_void_p(hw.w_up.data_ptr()),ctypes.c_void_p(xn.data_ptr()),ctypes.c_void_p(out.data_ptr()),M,256,4,2048,st)
  for _ in range(20): ours(); prod()
  torch.cuda.synchronize()
  def timeit(f,n=500):
    s=torch.cuda.Event(True); e=torch.cuda.Event(True); s.record()
    for _ in range(n): f()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e)*1000/n
  print('M',M,'ours_us',round(timeit(ours),2),'prod_us',round(timeit(prod),2))
