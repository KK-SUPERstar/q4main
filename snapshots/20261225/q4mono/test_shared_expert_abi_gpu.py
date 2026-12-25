"""GPU Gate-1 + alias test for split shared-expert ABI (no extra launch, no copy).

Checks:
1. moe_seg2_chain fused w13_s/w2_s path == split w_s_gate/w_s_up/w_s_down path bit-exact.
2. vllm_weight_alias._bind_moe accepts separate shared_expert gate/up/down with zero-copy records.
3. shared_expert=None (fused into experts) is rejected loudly instead of copying.
"""
import ctypes, torch
import mono_engine as me
import vllm_weight_alias as va

dev = torch.device('cuda:0')
M = 3; HIDDEN=2048; E=256; TOPK=8; I=256; GN=512
torch.manual_seed(77)
bf = lambda t: t.to(torch.bfloat16).contiguous()

# --- 1. kernel-level fused vs split shared-expert ABI ---
L = ctypes.CDLL('/workspace/build/ledger_cur/libq4layersplit_sh.so')
L.q4_split_moe_launch.argtypes=[ctypes.c_void_p, ctypes.c_void_p]

# HC mlp weights/workspace (only needs valid buffers; same inputs for both runs)
def mkhc(seed):
    torch.manual_seed(seed)
    nw = (1.0 + 0.1*torch.randn(8192, device=dev)).to(torch.bfloat16).contiguous()
    wd = (0.02*torch.randn(272, 8192, device=dev)).to(torch.bfloat16).contiguous()
    wu = (0.02*torch.randn(8192, 256, device=dev)).to(torch.bfloat16).contiguous()
    return me.HCWeights.__new__(me.HCWeights), (nw, wd, wu)
hcw, (nw, wd, wu) = mkhc(81); hcw.norm=nw; hcw.w_down=wd; hcw.w_up=wu
hws = me.HCWorkspace(dev, M)
res = bf(torch.randn(M, 8192, device=dev)*0.5)
pblk = bf(torch.randn(M, 2048, device=dev)*0.3)
pinj = bf(torch.randn(M, 4, device=dev)*0.3)
# hc_mlp: residual_out=res, prev_block=pblk, prev_inj=pinj -> block_input x = ws.bi
hp = me.HP()
hp.residual=res.data_ptr(); hp.prev_block=pblk.data_ptr(); hp.prev_inj=pinj.data_ptr()
hp.norm_w=nw.data_ptr(); hp.w_down=wd.data_ptr(); hp.w_up=wu.data_ptr()
hp.residual_out=hws.ro.data_ptr(); hp.xn=hws.xn.data_ptr(); hp.lora=hws.lora.data_ptr()
hp.injection=hws.inj.data_ptr(); hp.block_input=hws.bi.data_ptr()
hp.sync_cnt=hws.sc.data_ptr(); hp.sync_rel=hws.sr.data_ptr()
hp.M=M; hp.has_prev=1; hp.eps=1e-6; hp.lora_ld=256

mw = me.MoEWeights(dev, seed=82)
# make deterministic non-zero shared weights for both layouts
torch.manual_seed(83)
w13s = bf(torch.randn(GN, HIDDEN, device=dev)*0.02)
w2s = bf(torch.randn(HIDDEN, I, device=dev)*0.02)
mw.w13_s = w13s; mw.w2_s = w2s
mw.w_s_gate = None; mw.w_s_up = None; mw.w_s_down = None
mws = me.MoEWorkspace(dev, M)
def make_lp(split):
    lp = me.LP(); lp.hc_attn = me.HP(); lp.gdn = me.GP(); lp.hc_mlp = hp; lp.M = M
    mp = me.MP()
    mp.x=hws.bi.data_ptr(); mp.w_router=mw.w_router.data_ptr(); mp.w13=mw.w13.data_ptr(); mp.w2=mw.w2.data_ptr()
    mp.logits=mws.logits.data_ptr(); mp.eid=mws.eid.data_ptr(); mp.wt=mws.wt.data_ptr(); mp.H=mws.H.data_ptr(); mp.gu=mws.gu.data_ptr()
    mp.out_partial=mws.out.data_ptr(); mp.sync_cnt=mws.sc.data_ptr(); mp.sync_rel=mws.sr.data_ptr(); mp.mb_tag=mws.mb.data_ptr()
    mp.M=M; mp.epoch_base=0
    mp.w13_s = 0 if split else w13s.data_ptr(); mp.w2_s = 0 if split else w2s.data_ptr()
    mp.wgate_s=mw.wgate_s.data_ptr(); mp.Hs=mws.Hs.data_ptr(); mp.gu_s=mws.gus.data_ptr(); mp.sg=mws.sg.data_ptr()
    if split:
        mp.w_s_gate = w13s[:256].contiguous().data_ptr() if False else w13s.data_ptr()  # row0 base = gate
        mp.w_s_up = w13s[256:].contiguous().data_ptr() if False else w13s[256:].data_ptr()
        mp.w_s_down = w2s.data_ptr()
    else:
        mp.w_s_gate = 0; mp.w_s_up = 0; mp.w_s_down = 0
    lp.moe = mp
    return lp

def run(lp, seed):
    torch.manual_seed(seed)
    mws.out.zero_(); mws.logits.zero_(); mws.eid.zero_(); mws.wt.zero_(); mws.H.zero_(); mws.gu.zero_(); mws.Hs.zero_(); mws.gus.zero_(); mws.sg.zero_(); mws.mb.zero_()
    hws.ro.zero_(); hws.xn.zero_(); hws.lora.zero_(); hws.inj.zero_(); hws.bi.zero_()
    rc = L.q4_split_moe_launch(ctypes.byref(lp), me.stream_ptr()); torch.cuda.synchronize()
    assert rc == 0, rc
    return mws.out.clone()

lp_fused = make_lp(False)
out_fused = run(lp_fused, 999)
lp_split = make_lp(True)
out_split = run(lp_split, 999)
eq = torch.equal(out_fused, out_split)
max_abs = (out_fused.float()-out_split.float()).abs().max().item()
print(f'SHARED_ABI kernel split_equals_fused={eq} max_abs={max_abs:.3e} finite={torch.isfinite(out_fused).all().item()}', flush=True)
assert eq, 'split shared-expert ABI must be bit-exact vs fused rows'
# Timing: same launch, same bytes; split ABI adds only row pointer selection.
def bench(lp, n=60):
    for _ in range(8): L.q4_split_moe_launch(ctypes.byref(lp), me.stream_ptr())
    torch.cuda.synchronize(); e0=torch.cuda.Event(True); e1=torch.cuda.Event(True); e0.record()
    for _ in range(n): L.q4_split_moe_launch(ctypes.byref(lp), me.stream_ptr())
    e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1)*1000.0/n
t_fused=bench(lp_fused); t_split=bench(lp_split)
print(f'SHARED_ABI bench_us fused={t_fused:.1f} split={t_split:.1f} delta={t_split-t_fused:+.1f}', flush=True)

# --- 2. alias contract on fake live module (CUDA tensors, no model load) ---
class WMod:
    def __init__(self, w): self.weight = w
class Exp:
    def __init__(self, w13, w2): self.w13_weight=w13; self.w2_weight=w2
class Shared:
    def __init__(self, g, u, d):
        self.gate_proj=WMod(g); self.up_proj=WMod(u); self.down_proj=WMod(d)
class MLP:
    def __init__(self, fused_shared=False):
        self.gate=WMod(mw.w_router); self.shared_expert_gate=WMod(mw.wgate_s)
        self.experts=Exp(mw.w13, mw.w2)
        if fused_shared: self.shared_expert=None
        else: self.shared_expert=Shared(w13s[:256], w13s[256:], w2s)
ledger = va.AliasLedger(0, dev)
mlp = MLP(False)
ns = va._bind_moe(ledger, mlp, 'Ltest.moe')
names = {r['name'] for r in ledger.report()}
ok = ('Ltest.moe.w_s_gate' in names and 'Ltest.moe.w_s_up' in names and 'Ltest.moe.w_s_down' in names
      and ns.w_s_gate.data_ptr()==w13s[:256].data_ptr()
      and ns.w_s_up.data_ptr()==w13s[256:].data_ptr()
      and ns.w_s_down.data_ptr()==w2s.data_ptr()
      and ns.w13_s is None and ns.w2_s is None)
print(f'ALIAS split_shared_bound={ok} records={len(names)}', flush=True)
assert ok
try:
    va._bind_moe(va.AliasLedger(0, dev), MLP(True), 'Lbad.moe')
    raised = False
except va.AliasError as e:
    raised = True; msg = str(e)
print(f'ALIAS fused_shared_rejected={raised} msg={msg if raised else ""}', flush=True)
assert raised
print('SHARED_ABI_GPU_PASS', flush=True)
