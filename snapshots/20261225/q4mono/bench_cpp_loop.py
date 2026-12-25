import ctypes,torch,sys
sys.path.insert(0,'/workspace/q4mono')
from real_weights import Checkpoint,pack_hc
import mono_engine as me
dev=torch.device('cuda:0'); cp=Checkpoint('/workspace/migrated/model_qwen4_exp'); hw=pack_hc(cp,'model.language_model.layers.0.mlp_hyper_connection',dev)
L=me.load_libs()['split']; ws=me.HCWorkspace(dev,4)
for name in ('q4_hc_s0_bench','q4_hc_s2_bench'):
  f=getattr(L,name); f.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int]; f.restype=ctypes.c_int
for M in (1,3):
  torch.manual_seed(5+M)
  hidden=torch.randn(M,8192,device=dev,dtype=torch.bfloat16); prev=torch.randn(M,2048,device=dev,dtype=torch.bfloat16); inj=torch.randn(M,4,device=dev,dtype=torch.bfloat16)
  down=torch.randn(M,272,device=dev,dtype=torch.bfloat16)
  hp=me.HP(); me._fill_hp(hp,hidden,prev,inj,hw,ws); hp.M=M; hp.lora=down[:,:256].data_ptr(); hp.lora_ld=272; hp.injection=down[:,256:260].data_ptr()
  st=torch.cuda.current_stream().cuda_stream; IT=200
  for name,fn in (('s0',L.q4_hc_s0_bench),('s2',L.q4_hc_s2_bench)):
    for _ in range(3): fn(ctypes.byref(hp),st,IT)
    torch.cuda.synchronize(); s=torch.cuda.Event(True); e=torch.cuda.Event(True); s.record(); fn(ctypes.byref(hp),st,IT); e.record(); torch.cuda.synchronize()
    print('M',M,name,round(s.elapsed_time(e)*1000/IT,2),'us')
