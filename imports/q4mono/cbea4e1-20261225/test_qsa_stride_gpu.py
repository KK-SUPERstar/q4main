"""Verify QSA main KV interleaved [B,1,PS,512] zero-copy path equals contiguous path."""
import sys, ctypes, torch
sys.path.insert(0, '/workspace/q4mono')
import mono_engine as me
dev = torch.device('cuda:0'); M = 3
torch.manual_seed(71)
wa = me.HCWeights(dev, 1); wm = me.HCWeights(dev, 2); qw = me.QSAWeights(dev, 3); mw = me.MoEWeights(dev, 4)
kw = dict(num_req=1, page_size=16, main_ptw=8, main_pages=8, idx_ptw=8, idx_pages=8, ringn=8)
A = me.QSALayer(dev, M, qw, mw, me.QSAWorkspace(dev, M, **kw), wa, wm)
B = me.QSALayer(dev, M, qw, mw, me.QSAWorkspace(dev, M, **kw), wa, wm)
kv = torch.zeros(8, 1, 16, 512, dtype=torch.bfloat16, device=dev)
B.qws.bind_main_cache(kv)
A.qws.main_bt[0] = torch.arange(8, dtype=torch.int32, device=dev); A.qws.idx_bt[0] = A.qws.main_bt[0]
B.qws.main_bt[0] = A.qws.main_bt[0]; B.qws.idx_bt[0] = A.qws.main_bt[0]
A.qws.ring.normal_(0, 0.2); B.qws.ring.copy_(A.qws.ring)
A.qws.cc.zero_(); B.qws.cc.zero_(); A.qws.kc.zero_(); A.qws.vc.zero_()
A.qws.isc.zero_(); B.qws.isc.zero_(); A.qws.psc.zero_(); B.qws.psc.zero_(); A.qws.csc.zero_(); B.qws.csc.zero_()
hidden = (torch.randn(M, 8192, device=dev) * 0.5).to(torch.bfloat16).contiguous()
pmlp = (torch.randn(M, 2048, device=dev) * 0.3).to(torch.bfloat16).contiguous()
pinj = (torch.randn(M, 4, device=dev) * 0.3).to(torch.bfloat16).contiguous()
pos = torch.tensor([7, 8, 9], dtype=torch.int32, device=dev); slot = torch.tensor([17, 18, 19], dtype=torch.int32, device=dev)
seq = torch.tensor([10], dtype=torch.int32, device=dev); t2r = torch.zeros(M, dtype=torch.int32, device=dev)
qsl = torch.tensor([0, 3], dtype=torch.int32, device=dev); comp = torch.tensor([-1, -1, 7], dtype=torch.int32, device=dev)
meta = dict(positions=pos, slots=slot, comp_slots=comp, seq_lens=seq, token_to_req=t2r, query_start_loc=qsl)
roA, injA, outA = A.mixer(hidden, pmlp, pinj, **meta)
roB, injB, outB = B.mixer(hidden, pmlp, pinj, **meta)
torch.cuda.synchronize()
# prepare cache contents: A stores kc/vc contiguous; B writes into interleaved kv
for name, a, b in (('attn_partial', outA, outB), ('hc_ro', roA, roB), ('inj', injA, injB)):
    print(name, 'exact=', torch.equal(a, b), 'max_abs=', (a.float() - b.float()).abs().max().item(), flush=True)
# check interleaved contents against contiguous
for m in range(M):
    s = int(slot[m]); pg, off = s // 16, s % 16
    ek = torch.equal(kv[pg, 0, off, :256], A.qws.kc[pg, off]); ev = torch.equal(kv[pg, 0, off, 256:], A.qws.vc[pg, off])
    print(f'slot{m}: K_exact={ek} V_exact={ev}', flush=True)
    assert ek and ev
assert torch.equal(outA, outB) and torch.equal(roA, roB) and torch.equal(injA, injB)
print('QSA_STRIDE_GPU_PASS')
