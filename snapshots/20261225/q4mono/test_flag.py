import sys, os, ctypes, torch, torch.distributed as dist
rank=int(os.environ['RANK']); world=2
os.environ.setdefault('MASTER_ADDR','127.0.0.1'); os.environ.setdefault('MASTER_PORT','29587')
dist.init_process_group('nccl',rank=rank,world_size=world); torch.cuda.set_device(rank); dev=torch.device(f'cuda:{rank}')
lib=ctypes.CDLL('/opt/dtk/lib/libamdhip64.so')
class H(ctypes.Structure): _fields_=[('b',ctypes.c_char*64)]
lib.hipMalloc.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_size_t]
lib.hipIpcGetMemHandle.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
lib.hipIpcOpenMemHandle.argtypes=[ctypes.POINTER(ctypes.c_void_p),H,ctypes.c_uint]
lib.hipMemset.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_size_t]
val=ctypes.c_int(); rc=lib.hipDeviceGetP2PAttribute(ctypes.byref(val),2,0,1)
if rank==0: print('native_atomic_supported rc',rc,'val',val.value,flush=True)
p=ctypes.c_void_p(); assert lib.hipMalloc(ctypes.byref(p),256)==0
lib.hipMemset(p,0,256); h=H(); assert lib.hipIpcGetMemHandle(ctypes.byref(h),p)==0
torch.cuda.synchronize(); dist.barrier()
objs=[None,None]; dist.all_gather_object(objs, ctypes.string_at(ctypes.addressof(h),64))
pp=ctypes.c_void_p(); assert lib.hipIpcOpenMemHandle(ctypes.byref(pp),H.from_buffer_copy(objs[1-rank]),1)==0
L=ctypes.CDLL('/workspace/build/libflag.so'); L.pp_launch.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
st=torch.cuda.current_stream().cuda_stream
import time
for kind,name in [(0,'volatile'),(2,'hipatomic'),(1,'atomic')]:
    dist.barrier()
    if rank==0: print('start',name,flush=True)
    e0=torch.cuda.Event(True); e1=torch.cuda.Event(True)
    e0.record()
    rc=L.pp_launch(kind,p,pp,50,ctypes.c_void_p(st)); torch.cuda.synchronize()
    e1.record(); torch.cuda.synchronize()
    if rank==0: print(name,'rc',rc,'us/iter',e0.elapsed_time(e1)*1000/50,flush=True)
dist.barrier(); dist.destroy_process_group()
