import runpy, ctypes, torch
ns=runpy.run_path('/public/home/[REDACTED_USER]/q4prep/mono/test_moe_seg2.py')
p=ns['mk'](0); lib=ns['lib']; out=ns['out']; ref=ns['out_ref']
def launch():
    st=ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    lib.q4moe_seg2_launch(ctypes.byref(p), st)
g=torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    for _ in range(10): launch()
for i in range(5):
    out.zero_(); g.replay(); torch.cuda.synchronize()
    d=(out.float().cpu()-ref.float().cpu()).abs().max().item()
    print('replay',i,'max_abs',d)
