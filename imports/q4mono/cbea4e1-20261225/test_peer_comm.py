import sys, os, ctypes, torch, torch.distributed as dist
sys.path.insert(0,'/workspace/q4mono')
rank=int(os.environ['RANK']); world=2
os.environ.setdefault('MASTER_ADDR','127.0.0.1'); os.environ.setdefault('MASTER_PORT','29585')
dist.init_process_group('nccl',rank=rank,world_size=world)
torch.cuda.set_device(rank); dev=torch.device(f'cuda:{rank}')
lib=ctypes.CDLL('/opt/dtk/lib/libamdhip64.so')
lib.hipMalloc.argtypes=[ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
lib.hipIpcGetMemHandle.argtypes=[ctypes.c_void_p, ctypes.c_void_p]
class H(ctypes.Structure): _fields_=[('b',ctypes.c_char*64)]
lib.hipIpcOpenMemHandle.argtypes=[ctypes.POINTER(ctypes.c_void_p), H, ctypes.c_uint]
def alloc(nbytes):
    p=ctypes.c_void_p(); rc=lib.hipMalloc(ctypes.byref(p), nbytes); assert rc==0, rc
    h=H(); rc=lib.hipIpcGetMemHandle(ctypes.byref(h), p); assert rc==0, ('get',rc)
    return p, ctypes.string_at(ctypes.addressof(h), 64)
n=1024
p_data,h_data=alloc(2*n*2)  # 2 slots bf16
p_flag,h_flag=alloc(2*4)
objs=[None,None]; dist.all_gather_object(objs, (h_data,h_flag))
ph_data,ph_flag=objs[1-rank]
buf_handle=H.from_buffer_copy(ph_data); flag_handle=H.from_buffer_copy(ph_flag)
pp_data=ctypes.c_void_p(); rc=lib.hipIpcOpenMemHandle(ctypes.byref(pp_data), buf_handle, 1); assert rc==0, ('open data',rc)
pp_flag=ctypes.c_void_p(); rc=lib.hipIpcOpenMemHandle(ctypes.byref(pp_flag), flag_handle, 1); assert rc==0, ('open flag',rc)
cuda=ctypes.CDLL('/opt/dtk/lib/libamdhip64.so')
# init flags via hipMemset
lib.hipMemset.argtypes=[ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
lib.hipMemset(p_flag, 0, 8)
torch.cuda.synchronize(); dist.barrier()
# init data with rank+1 in first n bf16
buf=torch.full((n,), float(rank+1), dtype=torch.bfloat16, device=dev)
# copy? allocate via hipMalloc not torch; just use peer_test only writes ld from buf; create buf via hipMalloc too
p_buf,hb=alloc(n*2)
# use torch tensor on dev then copy via hipMemcpy? simpler allocate torch buf and pass pointer (works for kernel args read; only ld/pd need IPC)
# We'll test using torch buf for buf
stream=torch.cuda.current_stream().cuda_stream
pl=ctypes.CDLL('/workspace/build/libpeer.so')
pl.peer_test_launch.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
dist.barrier()
rc=pl.peer_test_launch(ctypes.c_void_p(buf.data_ptr()), p_data, pp_data, p_flag, pp_flag, 1, n, ctypes.c_void_p(stream))
torch.cuda.synchronize()
got=buf.float()[:4].tolist()
if rank==0: print('rc',rc,'got',got,'expected',3.0)
dist.barrier()
for g in range(2,6):
    buf.fill_(float(rank+1))
    dist.barrier()
    rc=pl.peer_test_launch(ctypes.c_void_p(buf.data_ptr()), p_data, pp_data, p_flag, pp_flag, g, n, ctypes.c_void_p(stream))
    torch.cuda.synchronize()
dist.barrier()
if rank==0: print('done got',buf.float()[:4].tolist(),'rc',rc)
dist.destroy_process_group()
