import ctypes, torch, time
lib=ctypes.CDLL('/workspace/build/libq4mtpcommit.so')
class MP(ctypes.Structure):
    _fields_=[("cc",ctypes.c_void_p),("sc",ctypes.c_void_p),("cl",ctypes.c_void_p),("sl",ctypes.c_void_p),("cn",ctypes.c_void_p),("sn",ctypes.c_void_p),("num_layers",ctypes.c_int),("sel",ctypes.c_int),("dtype",ctypes.c_int),("sel_dev",ctypes.c_void_p)]
lib.q4_mtp_commit_launch.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
lib.q4_mtp_fence_launch.argtypes=[ctypes.c_void_p]
dev='cuda:0'; L=30; M=4; NC=4096*3; NS=16*128*128
torch.manual_seed(3)
cc=[torch.randn(M,NC,device=dev) for _ in range(L)]; sc=[torch.randn(M,NS,device=dev)*0.05 for _ in range(L)]
cl=[torch.zeros(NC,device=dev) for _ in range(L)]; sl=[torch.zeros(NS,device=dev) for _ in range(L)]
def ptrs(ts): return torch.tensor([t.data_ptr() for t in ts],dtype=torch.int64,device=dev)
# host pointer arrays copied to device int64 arrays
ccp=torch.tensor([t.data_ptr() for t in cc],dtype=torch.int64,device=dev)
scp=torch.tensor([t.data_ptr() for t in sc],dtype=torch.int64,device=dev)
clp=torch.tensor([t.data_ptr() for t in cl],dtype=torch.int64,device=dev)
slp=torch.tensor([t.data_ptr() for t in sl],dtype=torch.int64,device=dev)
cn=torch.full((L,),NC,dtype=torch.int32,device=dev); sn=torch.full((L,),NS,dtype=torch.int32,device=dev)
def run(sel, sel_dev=0):
    p=MP(ccp.data_ptr(),scp.data_ptr(),clp.data_ptr(),slp.data_ptr(),cn.data_ptr(),sn.data_ptr(),L,sel,0,sel_dev)
    st=ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    rc=lib.q4_mtp_commit_launch(ctypes.byref(p),64,st); assert rc==0,rc
    torch.cuda.synchronize()
# abort before any commit leaves live zeros
assert all((t.abs().max().item()==0) for t in cl)
sel=2  # accepted=3 -> candidate slot index accepted-1
run(sel)
for i in range(L):
    assert torch.equal(cl[i],cc[i][sel]), i
    assert torch.equal(sl[i],sc[i][sel]), i
# second commit overwrites live with sel=0; other rows never leak
run(0)
for i in range(L):
    assert torch.equal(cl[i],cc[i][0]) and torch.equal(sl[i],sc[i][0]), i
# device-side selector: sel_dev overrides host sel (graph-safe path)
sel_t=torch.tensor([1],dtype=torch.int32,device=dev)
run(0, sel_t.data_ptr())
for i in range(L):
    assert torch.equal(cl[i],cc[i][1]) and torch.equal(sl[i],sc[i][1]), i
sel_t.fill_(2); run(0, sel_t.data_ptr())
for i in range(L):
    assert torch.equal(cl[i],cc[i][2]) and torch.equal(sl[i],sc[i][2]), i
# timing 100 commits
e0=torch.cuda.Event(True); e1=torch.cuda.Event(True); p=MP(ccp.data_ptr(),scp.data_ptr(),clp.data_ptr(),slp.data_ptr(),cn.data_ptr(),sn.data_ptr(),L,1,0)
st=ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
for _ in range(10): lib.q4_mtp_commit_launch(ctypes.byref(p),64,st)
torch.cuda.synchronize(); e0.record()
for _ in range(100): lib.q4_mtp_commit_launch(ctypes.byref(p),64,st)
e1.record(); torch.cuda.synchronize()
print(f"mtp_commit layers={L} exact=True us={e0.elapsed_time(e1)*1000/100:.2f}")
