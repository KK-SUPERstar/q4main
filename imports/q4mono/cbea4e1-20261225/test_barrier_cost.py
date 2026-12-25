import ctypes,torch
L=ctypes.CDLL('/workspace/build/libbarrierbench.so'); L.run_bench.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
c=torch.zeros(1,dtype=torch.int32,device='cuda'); r=torch.zeros(1,dtype=torch.int32,device='cuda'); st=ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
for ncta in (240,256):
  for _ in range(2): L.run_bench(c.data_ptr(),r.data_ptr(),100,ncta,st)
  torch.cuda.synchronize(); e0=torch.cuda.Event(True); e1=torch.cuda.Event(True); e0.record()
  for _ in range(10): L.run_bench(c.data_ptr(),r.data_ptr(),100,ncta,st)
  e1.record(); torch.cuda.synchronize(); print('ncta',ncta,'grid_barrier_us',e0.elapsed_time(e1)*1000/10/100)
