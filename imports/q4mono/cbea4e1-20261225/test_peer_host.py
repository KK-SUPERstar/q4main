import sys, os, ctypes, mmap, torch, torch.distributed as dist
sys.path.insert(0,'/workspace/q4mono')
from mono_engine import PeerComm
rank=int(os.environ['RANK']); world=2
os.environ.setdefault('MASTER_ADDR','127.0.0.1'); os.environ.setdefault('MASTER_PORT','29590')
dist.init_process_group('nccl',rank=rank,world_size=world); torch.cuda.set_device(rank); dev=torch.device(f'cuda:{rank}')
lib=ctypes.CDLL('/opt/dtk/lib/libamdhip64.so')
lib.hipHostRegister.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_uint]
lib.hipHostGetDevicePointer.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_void_p,ctypes.c_uint]
f=open('/dev/shm/q4hostflag_peer','wb+'); f.truncate(4096); f.flush(); mm=mmap.mmap(f.fileno(),4096,flags=mmap.MAP_SHARED,prot=mmap.PROT_READ|mmap.PROT_WRITE)
buf=(ctypes.c_char*4096).from_buffer(mm); base=ctypes.addressof(buf)
for i in range(0,4096,4): ctypes.cast(base+i,ctypes.POINTER(ctypes.c_int))[0]=0
assert lib.hipHostRegister(ctypes.c_void_p(base),4096,3)==0
dptr=ctypes.c_void_p(); assert lib.hipHostGetDevicePointer(ctypes.byref(dptr),ctypes.c_void_p(base),0)==0
# reuse PeerComm allocation by constructing lightweight: allocate data via hipMalloc IPC like PeerComm
class PC(ctypes.Structure): _fields_=[("data",ctypes.c_void_p),("peer_data",ctypes.c_void_p),("flags",ctypes.c_void_p),("peer_flags",ctypes.c_void_p),("gen",ctypes.c_int),("enabled",ctypes.c_int)]
pc=PeerComm(rank)
ld=pc.pc.data; pd=pc.pc.peer_data
L=ctypes.CDLL('/workspace/build/libpeerhost.so'); L.ph_launch.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*3+[ctypes.c_void_p]*3
sc=torch.zeros(1,dtype=torch.int32,device=dev); sr=torch.zeros(1,dtype=torch.int32,device=dev)
b=torch.full((6144,),float(rank+1),dtype=torch.bfloat16,device=dev)
st=torch.cuda.current_stream().cuda_stream
dist.barrier()
for gen in range(1,31):
    b.fill_(float(rank+1)); dist.barrier()
    assert L.ph_launch(b.data_ptr(),ld,pd,dptr,rank,gen,6144,sc.data_ptr(),sr.data_ptr(),ctypes.c_void_p(st))==0
    torch.cuda.synchronize()
    ok=(b.float()==3.0).all().item()
    if rank==0 and (gen<=3 or not ok): print('gen',gen,'ok',ok,'sample',b.float()[:2].tolist(),flush=True)
    dist.barrier()
e0=torch.cuda.Event(True); e1=torch.cuda.Event(True); e0.record()
for gen in range(31,131):
    L.ph_launch(b.data_ptr(),ld,pd,dptr,rank,gen,6144,sc.data_ptr(),sr.data_ptr(),ctypes.c_void_p(st))
e1.record(); torch.cuda.synchronize()
if rank==0: print('us/iter',e0.elapsed_time(e1)*1000/100)
dist.barrier(); dist.destroy_process_group()
