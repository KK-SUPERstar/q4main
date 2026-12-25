import sys, os, ctypes, torch, torch.distributed as dist
rank=int(os.environ['RANK']); world=2
os.environ.setdefault('MASTER_ADDR','127.0.0.1'); os.environ.setdefault('MASTER_PORT','29588')
dist.init_process_group('nccl',rank=rank,world_size=world); torch.cuda.set_device(rank); dev=torch.device(f'cuda:{rank}')
lib=ctypes.CDLL('/opt/dtk/lib/libamdhip64.so')
class H(ctypes.Structure): _fields_=[('b',ctypes.c_char*64)]
lib.hipMalloc.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_size_t]
lib.hipIpcGetMemHandle.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
lib.hipIpcOpenMemHandle.argtypes=[ctypes.POINTER(ctypes.c_void_p),H,ctypes.c_uint]
lib.hipMemset.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_size_t]
p=ctypes.c_void_p(); assert lib.hipMalloc(ctypes.byref(p),128)==0
lib.hipMemset(p,0,128); h=H(); assert lib.hipIpcGetMemHandle(ctypes.byref(h),p)==0
obs=torch.full((1,),-1,dtype=torch.int32,device=dev)
torch.cuda.synchronize(); dist.barrier()
objs=[None,None]; dist.all_gather_object(objs, ctypes.string_at(ctypes.addressof(h),64))
pp=ctypes.c_void_p(); assert lib.hipIpcOpenMemHandle(ctypes.byref(pp),H.from_buffer_copy(objs[1-rank]),1)==0
L=ctypes.CDLL('/workspace/build/libflag2.so'); L.pp_step_launch.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
st=torch.cuda.current_stream().cuda_stream
for kind,name in [(0,'volatile'),(2,'hipatomic'),(1,'atomic')]:
    for gen in range(1,7):
        dist.barrier()
        assert L.pp_step_launch(kind,p,pp,gen,obs.data_ptr(),ctypes.c_void_p(st))==0
        torch.cuda.synchronize()
        if rank==0: print(name,gen,'obs',obs.item(),flush=True)
        dist.barrier()
dist.barrier(); dist.destroy_process_group()
