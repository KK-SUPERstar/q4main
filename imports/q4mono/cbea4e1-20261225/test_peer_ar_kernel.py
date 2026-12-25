import sys, os, ctypes, torch, torch.distributed as dist
sys.path.insert(0,'/workspace/q4mono')
from mono_engine import PeerComm
rank=int(os.environ['RANK']); world=2
os.environ.setdefault('MASTER_ADDR','127.0.0.1'); os.environ.setdefault('MASTER_PORT','29586')
dist.init_process_group('nccl',rank=rank,world_size=world); torch.cuda.set_device(rank); dev=torch.device(f'cuda:{rank}')
L=ctypes.CDLL('/workspace/build/libpeertest.so')
L.ar_launch.argtypes=[ctypes.c_void_p]*7; L.bar_launch.argtypes=[ctypes.c_void_p]*3; L.ar_nobar_launch.argtypes=[ctypes.c_void_p]*5
sc=torch.zeros(1,dtype=torch.int32,device=dev); sr=torch.zeros(1,dtype=torch.int32,device=dev)
st=torch.cuda.current_stream().cuda_stream
dist.barrier(); rc=L.bar_launch(sc.data_ptr(),sr.data_ptr(),ctypes.c_void_p(st)); torch.cuda.synchronize()
if rank==0: print('barrier240 rc',rc,'sr',sr.item(),flush=True)
pc=PeerComm(rank)
buf=torch.full((6144,),float(rank+1),dtype=torch.bfloat16,device=dev)
dist.barrier()
rc=L.ar_launch(buf.data_ptr(),ctypes.byref(pc.pc),1,6144,sc.data_ptr(),sr.data_ptr(),ctypes.c_void_p(st)); torch.cuda.synchronize()
if rank==0: print('ar1 rc',rc,'got',buf.float()[:3].tolist(),flush=True)
dist.barrier()
import time
for g in range(2,6):
    rc=L.ar_launch(buf.data_ptr(),ctypes.byref(pc.pc),g,6144,sc.data_ptr(),sr.data_ptr(),ctypes.c_void_p(st))
    torch.cuda.synchronize(); dist.barrier()
    if rank==0: print('gen',g,'ok',buf.float()[:2].tolist(),flush=True)
if rank==0: print('done',buf.float()[:3].tolist(),'rc',rc,flush=True)
# timing
torch.cuda.synchronize(); dist.barrier(); e0=torch.cuda.Event(True); e1=torch.cuda.Event(True)
e0.record()
for g in range(20,40):
    rc=L.ar_launch(buf.data_ptr(),ctypes.byref(pc.pc),g,6144,sc.data_ptr(),sr.data_ptr(),ctypes.c_void_p(st))
e1.record(); torch.cuda.synchronize()
if rank==0: print(f'ar_us={e0.elapsed_time(e1)*1000/100:.2f}')
dist.barrier(); dist.destroy_process_group()
