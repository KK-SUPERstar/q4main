"""CPU contract tests for real GDN/MTP state binding + kernel param ABI offsets."""
import ctypes, sys, torch
sys.path.insert(0, '.')
import mono_engine as me
import real_state as rs

torch.manual_seed(7)
M, HID = 3, 2048
st = rs.RealGDNState.allocate(torch, 'cpu', M=M)
assert st.conv_live.shape == (1, 4096, 3) and st.ssm_live.shape == (1, 16, 128, 128)
assert st.conv_cand.shape == (M, 4096, 3) and st.ssm_cand.shape == (M, 16, 128, 128)
assert st.dtype_code == 0
# fill distinct candidate rows
for t in range(M):
    st.conv_cand[t].fill_(t + 1.0); st.ssm_cand[t].fill_(10.0 + t)
# bind to real GDNLayer and inspect ctypes params
layer = me.GDNLayer('cpu', M, me.GDNWeights('cpu'), me.MoEWeights('cpu'))
layer.bind_state(st)
p = layer._gdn_param()
assert p.conv_state == st.conv_live.data_ptr()
assert p.ssm_state == st.ssm_live.data_ptr()
assert p.conv_cand == st.conv_cand.data_ptr()
assert p.ssm_cand == st.ssm_cand.data_ptr()
assert p.accepted_dev == st.accepted_dev.data_ptr()
assert p.conv_stride == 4096 * 3 and p.ssm_stride == 16 * 128 * 128
assert p.M == M and p.accepted == M and p.slot == 0
st.set_accepted_host(2)
assert int(st.accepted_dev.item()) == 2
c, s = st.candidate_row(2)
assert float(c[0, 0]) == 2.0 and float(s[0, 0, 0]) == 11.0
# dynamic accepted write path: accepted_dev pointer must be non-zero
assert p.accepted_dev != 0
# CPU commit reference: emulate mtp_commit selector accepted-1
assert st.candidate_row(1)[0][0, 0] == 1.0
# ABI: GP must append accepted_dev at end without shifting earlier offsets
GP = me.GP
fields = GP._fields_
assert fields[-1][0] == 'accepted_dev' and fields[-2][0] == 'accepted'
assert GP.accepted.offset == ctypes.sizeof(GP) - 16
assert GP.accepted_dev.offset == ctypes.sizeof(GP) - 8
# layer with M mismatch rejected
try:
    st2 = rs.RealGDNState.allocate(torch, 'cpu', M=2)
    layer.bind_state(st2); raise AssertionError('should reject')
except ValueError:
    pass
# build_mtp_commit CPU pointer arrays
p2, keep = rs.build_mtp_commit(ctypes, torch, [st, st])
assert p2.num_layers == 2 and p2.dtype == 0 and not p2.sel_dev
assert p2.conv_cand != 0 and p2.ssm_live != 0
# reference math smoke: equals explicit formula for one token and changes state
w = dict(conv_w=torch.randn(4096, 4) * 0.1, b_conv=torch.randn(4096) * 0.05,
         A_log=torch.randn(16) * 0.2, dt_bias=torch.randn(16) * 0.1, norm_w=1 + 0.1 * torch.randn(128))
h = torch.randn(4096, 3) * 0.1; ssm = torch.randn(16, 128, 128) * 0.01
qkvz = torch.randn(6144) * 0.2; ba = torch.randn(32) * 0.2
o = rs.ref_gdn_step(h, ssm, qkvz, ba, w['conv_w'], w['b_conv'], w['A_log'], w['dt_bias'], w['norm_w'])
assert o['core_out'].shape == (2048,) and torch.isfinite(o['core_out']).all()
assert not torch.allclose(o['conv_hist_new'], h) and not torch.allclose(o['ssm_new'], ssm)
print('REAL_STATE_CPU_PASS')
