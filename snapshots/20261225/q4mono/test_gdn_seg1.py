import ctypes, torch, time

class Params(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_void_p), ("w_qkvz", ctypes.c_void_p), ("w_ba", ctypes.c_void_p),
        ("w_conv", ctypes.c_void_p), ("b_conv", ctypes.c_void_p),
        ("A_log", ctypes.c_void_p), ("dt_bias", ctypes.c_void_p),
        ("conv_state", ctypes.c_void_p), ("ssm_state", ctypes.c_void_p),
        ("norm_w", ctypes.c_void_p), ("w_out", ctypes.c_void_p),
        ("qkvz", ctypes.c_void_p), ("ba", ctypes.c_void_p),
        ("conv_out", ctypes.c_void_p), ("core_out", ctypes.c_void_p),
        ("norm_out", ctypes.c_void_p), ("out_partial", ctypes.c_void_p),
        ("sync_cnt", ctypes.c_void_p), ("sync_rel", ctypes.c_void_p),
        ("slot", ctypes.c_int), ("ssm_stride", ctypes.c_int), ("conv_stride", ctypes.c_int),
        ("eps", ctypes.c_float), ("scale", ctypes.c_float),
        ("epoch_base", ctypes.c_int), ("state_bf16", ctypes.c_int),
    ]

lib = ctypes.CDLL("/public/home/[REDACTED_USER]/q4prep/mono/libq4gdnseg1.so")
lib.q4gdn_seg1_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]

torch.manual_seed(7)
dev = torch.device("cuda:0")
HID, KEY, VAL, HK, HV, D = 2048, 1024, 2048, 8, 16, 128
QKVZ, QKV, BA = 6144, 4096, 32

def bf(t): return t.to(torch.bfloat16).contiguous()

x = bf(torch.randn(HID) * 0.5)
w_qkvz = bf(torch.randn(QKVZ, HID) * 0.02)
w_ba = bf(torch.randn(BA, HID) * 0.02)
w_conv = bf(torch.randn(QKV, 4) * 0.2)
b_conv = bf(torch.randn(QKV) * 0.1)
A_log = torch.randn(HV) * 0.5
dt_bias = torch.randn(HV) * 0.3
norm_w = bf(torch.randn(D) * 0.1 + 1.0)
w_out = bf(torch.randn(HID, VAL) * 0.02)
slots, slot = 3, 1
conv_state0 = (torch.randn(slots, QKV, 3) * 0.1)
ssm_state0 = (torch.randn(slots, HV, D, D) * 0.05)
state_bf16 = 0
if state_bf16:
    conv_state = bf(conv_state0); ssm_state = bf(ssm_state0)
else:
    conv_state = conv_state0.float().contiguous(); ssm_state = ssm_state0.float().contiguous()

d = lambda t: t.to(dev).contiguous()
xd, wq, wb, wc, bc, Al, dt, nw, wo = map(d, [x, w_qkvz, w_ba, w_conv, b_conv, A_log.float(), dt_bias.float(), norm_w, w_out])
csd, ssd = conv_state.to(dev), ssm_state.to(dev)
qkvz = torch.zeros(QKVZ, dtype=torch.bfloat16, device=dev)
ba = torch.zeros(BA, dtype=torch.bfloat16, device=dev)
conv_out = torch.zeros(QKV, dtype=torch.bfloat16, device=dev)
core_out = torch.zeros(VAL, dtype=torch.bfloat16, device=dev)
norm_out = torch.zeros(VAL, dtype=torch.bfloat16, device=dev)
out_partial = torch.zeros(HID, dtype=torch.bfloat16, device=dev)
sync_cnt = torch.zeros(1, dtype=torch.int32, device=dev)
sync_rel = torch.zeros(1, dtype=torch.int32, device=dev)

def call(epoch_base):
    p = Params()
    p.x = xd.data_ptr(); p.w_qkvz = wq.data_ptr(); p.w_ba = wb.data_ptr()
    p.w_conv = wc.data_ptr(); p.b_conv = bc.data_ptr()
    p.A_log = Al.data_ptr(); p.dt_bias = dt.data_ptr()
    p.conv_state = csd.data_ptr(); p.ssm_state = ssd.data_ptr()
    p.norm_w = nw.data_ptr(); p.w_out = wo.data_ptr()
    p.qkvz = qkvz.data_ptr(); p.ba = ba.data_ptr(); p.conv_out = conv_out.data_ptr()
    p.core_out = core_out.data_ptr(); p.norm_out = norm_out.data_ptr(); p.out_partial = out_partial.data_ptr()
    p.sync_cnt = sync_cnt.data_ptr(); p.sync_rel = sync_rel.data_ptr()
    p.slot = slot; p.ssm_stride = HV*D*D; p.conv_stride = QKV*3
    p.eps = 1e-5; p.scale = 128 ** -0.5
    p.epoch_base = epoch_base; p.state_bf16 = state_bf16
    stream = torch.cuda.current_stream().cuda_stream
    rc = lib.q4gdn_seg1_launch(ctypes.byref(p), ctypes.c_void_p(stream))
    torch.cuda.synchronize()
    assert rc == 0, rc

call(0)

# ---------- reference (float32 math, bf16 rounding at production boundaries) ----------
xf = x.float()
qkvz_ref = (w_qkvz.float() @ xf).to(torch.bfloat16)
ba_ref = (w_ba.float() @ xf).to(torch.bfloat16)
cs_ref = conv_state0.clone().float()
ss_ref = ssm_state0.clone().float()
# conv
cs = cs_ref[slot]
xq = qkvz_ref[:QKV].float()
# note: above expression built for readability; recompute explicitly
conv_lin = cs[:,0]*w_conv.float()[:,0] + cs[:,1]*w_conv.float()[:,1] + cs[:,2]*w_conv.float()[:,2] + xq*w_conv.float()[:,3] + b_conv.float()
conv_ref = torch.nn.functional.silu(conv_lin).to(torch.bfloat16)
new_cs = torch.stack([cs[:,1], cs[:,2], xq], 1)
# scan
cf = conv_ref.float()
q = cf[:KEY].view(HK, D); k = cf[KEY:2*KEY].view(HK, D); v = cf[2*KEY:].view(HV, D)
q = q * torch.rsqrt((q*q).sum(-1, keepdim=True) + 1e-6) * (D ** -0.5)
k = k * torch.rsqrt((k*k).sum(-1, keepdim=True) + 1e-6)
ba_f = ba_ref.float(); b_l = ba_f[:HV]; a_l = ba_f[HV:]
xv = a_l + dt_bias.float()
sp = torch.where(xv <= 20, torch.log1p(torch.exp(xv)), xv)
decay = torch.exp(-torch.exp(A_log.float()) * sp)
beta = torch.sigmoid(b_l)
core_ref = torch.zeros(HV, D)
for h in range(HV):
    kh = h // 2
    S = ss_ref[slot, h].clone()  # [V,K]
    S = S * decay[h]
    kvdot = S @ k[kh]
    dd = (v[h] - kvdot) * beta[h]
    S = S + dd[:, None] * k[kh][None, :]
    o = S @ q[kh]
    core_ref[h] = o
    ss_ref[slot, h] = S
core_bf = core_ref.to(torch.bfloat16)
# norm
z = qkvz_ref[QKV:].view(HV, D).float()
normed = core_bf.float() * torch.rsqrt((core_bf.float()**2).mean(-1, keepdim=True) + 1e-5) * norm_w.float()
norm_ref = (normed * torch.nn.functional.silu(z)).to(torch.bfloat16).view(-1)
out_ref = (w_out.float() @ norm_ref.float()).to(torch.bfloat16)

def rep(name, a, b):
    a = a.float().cpu(); b = b.float().cpu()
    diff = (a - b).abs()
    rel = diff.max().item() / (b.abs().max().item() + 1e-12)
    print(f"{name:10s} max_abs={diff.max().item():.3e} rel={rel:.3e} exact={(a==b).float().mean().item():.4f}")

rep("qkvz", qkvz.cpu(), qkvz_ref)
rep("ba", ba.cpu(), ba_ref)
rep("conv", conv_out.cpu(), conv_ref)
rep("conv_state", csd[slot].cpu(), new_cs)
rep("ssm_state", ssd[slot].cpu(), ss_ref[slot])
rep("core", core_out.cpu().view(HV, D), core_bf)
rep("norm", norm_out.cpu(), norm_ref)
rep("out_part", out_partial.cpu(), out_ref)

# timing: cuda events over 200 launches (epoch strictly increasing)
n = 200
torch.cuda.synchronize()
ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
base = 4
ev0.record()
for i in range(n):
    p = Params()
    p.x = xd.data_ptr(); p.w_qkvz = wq.data_ptr(); p.w_ba = wb.data_ptr()
    p.w_conv = wc.data_ptr(); p.b_conv = bc.data_ptr()
    p.A_log = Al.data_ptr(); p.dt_bias = dt.data_ptr()
    p.conv_state = csd.data_ptr(); p.ssm_state = ssd.data_ptr()
    p.norm_w = nw.data_ptr(); p.w_out = wo.data_ptr()
    p.qkvz = qkvz.data_ptr(); p.ba = ba.data_ptr(); p.conv_out = conv_out.data_ptr()
    p.core_out = core_out.data_ptr(); p.norm_out = norm_out.data_ptr(); p.out_partial = out_partial.data_ptr()
    p.sync_cnt = sync_cnt.data_ptr(); p.sync_rel = sync_rel.data_ptr()
    p.slot = slot; p.ssm_stride = HV*D*D; p.conv_stride = QKV*3
    p.eps = 1e-5; p.scale = 128 ** -0.5
    p.epoch_base = base + i * 4; p.state_bf16 = state_bf16
    rc = lib.q4gdn_seg1_launch(ctypes.byref(p), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    assert rc == 0, rc
ev1.record(); torch.cuda.synchronize()
print(f"event_avg_us={ev0.elapsed_time(ev1)*1e3/n:.1f}")
