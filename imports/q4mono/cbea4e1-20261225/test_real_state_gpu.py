"""GPU verification: candidate write-only, deferred commit selector, prefix equality."""
import sys, ctypes, torch
sys.path.insert(0, '/workspace/q4mono')
import mono_engine as me, real_state as rs
dev = torch.device('cuda:0')
torch.manual_seed(211)
wa = me.HCWeights(dev, 100); wm = me.HCWeights(dev, 101); gw = me.GDNWeights(dev, 102); mw = me.MoEWeights(dev, 103)
M = 3
hidden = (torch.randn(M, 8192, device=dev) * 0.5).to(torch.bfloat16).contiguous()
pmlp = (torch.randn(M, 2048, device=dev) * 0.3).to(torch.bfloat16).contiguous()
pinj = (torch.randn(M, 4, device=dev) * 0.3).to(torch.bfloat16).contiguous()
init_conv = torch.randn(4096, 3, device=dev) * 0.1
init_ssm = torch.randn(16, 128, 128, device=dev) * 0.02

def fresh_state(candidate):
    s = rs.RealGDNState.allocate(torch, dev, M=M, candidate=candidate)
    s.conv_live[0].copy_(init_conv); s.ssm_live[0].copy_(init_ssm)
    return s

# 1) verify candidate write-only path
st = fresh_state(True)
live_copy_c = st.conv_live.clone(); live_copy_s = st.ssm_live.clone()
st.set_accepted_host(2)  # must be ignored in candidate mode
l = me.GDNLayer(dev, M, gw, mw, wa, wm).bind_state(st)
l.mixer(hidden, pmlp, pinj); torch.cuda.synchronize()
print('live_unchanged', torch.equal(st.conv_live, live_copy_c), torch.equal(st.ssm_live, live_copy_s), flush=True)
assert torch.equal(st.conv_live, live_copy_c) and torch.equal(st.ssm_live, live_copy_s)

# 2) prefix equality: candidate row t == state after a non-candidate run on prefix M=t+1
for t in range(M):
    mt = t + 1
    ls = me.GDNLayer(dev, mt, gw, mw, wa, wm)
    st_ref = fresh_state(False).__class__.allocate(torch, dev, M=mt, candidate=False)
    st_ref.conv_live[0].copy_(init_conv); st_ref.ssm_live[0].copy_(init_ssm)
    st_ref.accepted_dev.fill_(mt)
    ls.bind_state(st_ref)
    h = hidden[:mt].contiguous(); pm = pmlp[:mt].contiguous(); pi = pinj[:mt].contiguous()
    ls.mixer(h, pm, pi); torch.cuda.synchronize()
    cc = st.conv_cand[t]; sc = st.ssm_cand[t]
    dc = (cc - st_ref.conv_live[0]).abs().max().item(); ds = (sc - st_ref.ssm_live[0]).abs().max().item()
    ec = torch.equal(cc, st_ref.conv_live[0]); es = torch.equal(sc, st_ref.ssm_live[0])
    print(f'row{t+1}: conv_max_abs={dc:.3e} exact={ec} ssm_max_abs={ds:.3e} exact={es}', flush=True)

# 3) deferred commit with device selector on GPU: commit row accepted-1 then compare
lib = ctypes.CDLL('/workspace/build/libq4mtpcommit.so')
lib.q4_mtp_commit_launch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
for acc in (1, 2, 3):
    st_live = fresh_state(False)
    st_accepted = st.accepted_dev.clone(); st_accepted.fill_(acc - 1)  # commit selector = accepted-1
    # pointer arrays on device
    cc = torch.tensor([st.conv_cand.data_ptr()], dtype=torch.int64, device=dev)
    sc = torch.tensor([st.ssm_cand.data_ptr()], dtype=torch.int64, device=dev)
    cl = torch.tensor([st_live.conv_live.data_ptr()], dtype=torch.int64, device=dev)
    sl = torch.tensor([st_live.ssm_live.data_ptr()], dtype=torch.int64, device=dev)
    cn = torch.tensor([rs.CONV_N], dtype=torch.int32, device=dev)
    sn = torch.tensor([rs.SSM_N], dtype=torch.int32, device=dev)
    class P(ctypes.Structure):
        _fields_ = [("a", ctypes.c_void_p), ("b", ctypes.c_void_p), ("c", ctypes.c_void_p), ("d", ctypes.c_void_p),
                    ("e", ctypes.c_void_p), ("f", ctypes.c_void_p), ("n", ctypes.c_int), ("sel", ctypes.c_int),
                    ("dtype", ctypes.c_int), ("sel_dev", ctypes.c_void_p)]
    p = P(cc.data_ptr(), sc.data_ptr(), cl.data_ptr(), sl.data_ptr(), cn.data_ptr(), sn.data_ptr(), 1, 0, 0, st_accepted.data_ptr())
    rc = lib.q4_mtp_commit_launch(ctypes.byref(p), 64, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); assert rc == 0, rc
    torch.cuda.synchronize()
    ec = torch.equal(st_live.conv_live[0], st.conv_cand[acc - 1]); es = torch.equal(st_live.ssm_live[0], st.ssm_cand[acc - 1])
    ok = ec and es
    print(f'commit accepted={acc}: conv_exact={ec} ssm_exact={es} dc={(st_live.conv_live[0]-st.conv_cand[acc-1]).abs().max().item():.3e} ds={(st_live.ssm_live[0]-st.ssm_cand[acc-1]).abs().max().item():.3e}', flush=True)
    assert ok
print('REAL_STATE_GPU_PASS')
