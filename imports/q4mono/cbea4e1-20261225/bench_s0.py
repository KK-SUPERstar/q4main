import ctypes,torch,sys
sys.path.insert(0,'/workspace/q4mono')
from real_weights import Checkpoint,pack_hc
from vllm.models.qwen4_exp.amd.ops import hc as phc
import mono_engine as me
dev=torch.device('cuda:0'); cp=Checkpoint('/workspace/migrated/model_qwen4_exp'); hw=pack_hc(cp,'model.language_model.layers.0.mlp_hyper_connection',dev)
L=me.load_libs()['split']; ws=me.HCWorkspace(dev,4)
for M in (1,2,3,4):
  torch.manual_seed(7+M)
  hidden=torch.randn(M,8192,device=dev,dtype=torch.bfloat16); prev=torch.randn(M,2048,device=dev,dtype=torch.bfloat16); inj=torch.randn(M,4,device=dev,dtype=torch.bfloat16)
  hp=me.HP(); me._fill_hp(hp,hidden,prev,inj,hw,ws); hp.M=M
  st=torch.cuda.current_stream().cuda_stream
  def ours(): L.q4_hc_s0_launch(ctypes.byref(hp),st)
  def prod(): phc._hc_combine_norm(hidden,prev,inj,hw.norm,1e-6,4)
  for _ in range(20): ours(); prod()
  torch.cuda.synchronize()
  def timeit(f,n=500):
    s=torch.cuda.Event(True); e=torch.cuda.Event(True); s.record()
    for _ in range(n): f()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e)*1000/n
  print('M',M,'s0_ours_us',round(timeit(ours),2),'s0_prod_us',round(timeit(prod),2))
