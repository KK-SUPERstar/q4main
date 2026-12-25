import sys, os, ctypes, mmap, torch, torch.distributed as dist
rank=int(os.environ['RANK']); world=2
os.environ.setdefault('MASTER_ADDR','127.0.0.1'); os.environ.setdefault('MASTER_PORT','29589')
dist.init_process_group('nccl',rank=rank,world_size=world); torch.cuda.set_device(rank); dev=torch.device(f'cuda:{rank}')
lib=ctypes.CDLL('/opt/dtk/lib/libamdhip64.so')
lib.hipHostRegister.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_uint]
lib.hipHostGetDevicePointer.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_void_p,ctypes.c_uint]
f=open('/dev/shm/q4hostflag','wb+'); f.truncate(4096); f.flush()
mm=mmap.mmap(f.fileno(),4096,flags=mmap.MAP_SHARED,prot=mmap.PROT_READ|mmap.PROT_WRITE)
buf=(ctypes.c_char*4096).from_buffer(mm); base=ctypes.addressof(buf)
for i in range(0,4096,4): ctypes.cast(base+i,ctypes.POINTER(ctypes.c_int))[0]=0
rc=lib.hipHostRegister(ctypes.c_void_p(base),4096,3); print('rank',rank,'hostreg rc',rc,flush=True)
dptr=ctypes.c_void_p(); rc=lib.hipHostGetDevicePointer(ctypes.byref(dptr),ctypes.c_void_p(base),0); print('rank',rank,'getdptr rc',rc,'ptr',hex(dptr.value or 0),flush=True)
L=ctypes.CDLL('/workspace/build/libhostflag.so')
L.hf_step_launch.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
L.hf_pp_launch.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
obs=torch.full((1,),-1,dtype=torch.int32,device=dev); st=torch.cuda.current_stream().cuda_stream
dist.barrier()
for kind,name in [(0,'volatile'),(1,'atomic')]:
    for gen in range(1,7):
        dist.barrier()
        assert L.hf_step_launch(kind,dptr,rank,gen,obs.data_ptr(),ctypes.c_void_p(st))==0
        torch.cuda.synchronize()
        if rank==0: print(name,gen,'obs',obs.item(),flush=True)
        dist.barrier()
# pingpong timing
for kind,name in [(0,'volatile'),(1,'atomic')]:
    dist.barrier()
    e0=torch.cuda.Event(True); e1=torch.cuda.Event(True); e0.record()
    rc=L.hf_pp_launch(kind,dptr,rank,200,ctypes.c_void_p(st)); torch.cuda.synchronize(); e1.record(); torch.cuda.synchronize()
    if rank==0: print(name,'pp rc',rc,'us/iter',e0.elapsed_time(e1)*1000/200,flush=True)
dist.barrier(); dist.destroy_process_group()
