"""Single-layer real BF16 weights: bind modern vLLM MoERunner layout zero-copy and test mono HC+MoE kernel."""
import os, sys, ctypes, torch
sys.path.insert(0, '/workspace/q4mono')
os.environ.setdefault('Q4_MONO_SPLIT_LIB', '/workspace/build/ledger_cur/libq4layersplit_sh.so')
import real_weights as rw
import q4_mono_hybrid as hm

MODEL = os.environ.get('Q4_MODEL', '/public/home/libaibai2/q4-release-dist/q4-release/q4home/qwen4_vllm/model_qwen4_exp')
dev = torch.device('cuda:0')
cp = rw.Checkpoint(MODEL)
layer = int(os.environ.get('Q4_LAYER', '0'))
rank = int(os.environ.get('Q4_RANK', '0'))
M = int(os.environ.get('Q4_M', '3'))
packed = rw.pack_layer(cp, layer, rank, tp=2, device=dev)
m = packed.moe
# Fake live MoERunner / Qwen3NextMLP modules with the exact current vLLM attribute layout.
fake_mlp = type('FakeMoERunner', (), {})()
fake_mlp.routed_experts = type('FakeRouted', (), {'w13_weight': m.w13, 'w2_weight': m.w2})()
fake_mlp.gate = type('FakeGate', (), {'weight': m.w_router})()
se = type('FakeShared', (), {})()
se.gate_up_proj = type('FakeGateUp', (), {'weight': m.w13_s})()
se.down_proj = type('FakeDown', (), {'weight': m.w2_s})()
se.expert_gate = type('FakeExpertGate', (), {'weight': m.wgate_s})()
fake_mlp._shared_experts = type('FakeWrap', (), {'_layer': se})()
# Production decoder passes the sparse-block wrapper (with .experts = MoERunner)
# as self.mlp; bind the wrapper path as well.
fake_mlp_wrapper = type('FakeSparseBlock', (), {'experts': fake_mlp})()
hc = packed.hc_mlp
fake_hc = type('FakeHC', (), {})()
fake_hc.hc_norm = type('FakeNorm', (), {'weight': hc.norm})()
fake_hc.input_mix_weight_down_block_inject = type('FakeDown', (), {'weight': hc.w_down})()
fake_hc.input_mix_weight_up = type('FakeUp', (), {'weight': hc.w_up})()

h = hm.HybridMoE(layer, fake_mlp_wrapper, fake_hc, dev, rank, max_m=4)
torch.manual_seed(1234 + layer * 17 + rank)
res = (torch.randn(M, 8192, device=dev) * 0.5).to(torch.bfloat16).contiguous()
attn = (torch.randn(M, 2048, device=dev) * 0.5).to(torch.bfloat16).contiguous()
inj = (torch.randn(M, 4, device=dev) * 0.2).to(torch.bfloat16).contiguous()

ro, out, inj_out = h.run(res, attn, inj)
torch.cuda.synchronize()
print('rc', h._last_rc, 'ro', tuple(ro.shape), float(ro.float().abs().max()), 'out', tuple(out.shape), float(out.float().abs().max()), 'inj', tuple(inj_out.shape), 'finite', bool(torch.isfinite(out).all()))
# Router reference computed from the exact kernel block_input.
x = h.hcm.bi[:M].clone()
wr = m.w_router.float(); logits_ref = x.float() @ wr.t()
probs = torch.softmax(logits_ref, dim=-1)
wtop, itop = torch.topk(probs, 8, dim=-1)
wtop = wtop / wtop.sum(-1, keepdim=True)
eid = h.mws.eid[:M*8].view(M, 8).long(); wt = h.mws.wt[:M*8].view(M, 8)
print('router_ids_match', bool(torch.equal(eid, itop)), 'ids_mismatch', int((eid != itop).sum()), 'wt_max_abs', float((wt - wtop).abs().max()), 'wt_exact', float((wt == wtop).float().mean()))
# Torch BF16 emulation of fused MoE + shared expert (local TP shard, no allreduce).
routed = torch.zeros(M, 2048, device=dev, dtype=torch.float32)
for mi in range(M):
    for j in range(8):
        e = int(eid[mi, j]); wj = float(wt[mi, j])
        g = (x[mi:mi+1].float() @ m.w13[e, :256].float().t())
        u = (x[mi:mi+1].float() @ m.w13[e, 256:].float().t())
        g = g.to(torch.bfloat16).float(); u = u.to(torch.bfloat16).float()
        gu = (torch.nn.functional.silu(g) * u).to(torch.bfloat16)
        d = (gu.float() @ m.w2[e].float().t())
        routed[mi] += wj * d[0]
routed_bf = routed.to(torch.bfloat16)
sg = torch.sigmoid(x.float() @ m.wgate_s.float().t()).squeeze(-1)
gsh = (x.float() @ m.w13_s[:256].float().t()).to(torch.bfloat16).float()
ush = (x.float() @ m.w13_s[256:].float().t()).to(torch.bfloat16).float()
gush = (torch.nn.functional.silu(gsh) * ush).to(torch.bfloat16)
shared_bf = ((gush.float() @ m.w2_s.float().t()) * sg[:, None]).to(torch.bfloat16)
ref = (routed_bf + shared_bf).to(torch.bfloat16)
d = (out.float() - ref.float()).abs()
print('vs_torch ref: max_abs', float(d.max()), 'exact_frac', float((out == ref).float().mean()), 'mean_abs', float(d.mean()), 'max_ulp_bf16_approx', float((d / (ref.float().abs() * 0.0078125 + 1e-6)).max()))
# repeat determinism
ro2, out2, inj2 = h.run(res, attn, inj); torch.cuda.synchronize()
print('repeat_ro', bool(torch.equal(ro, ro2)), 'repeat_out', bool(torch.equal(out, out2)), 'repeat_inj', bool(torch.equal(inj_out, inj2)))
# boundary safety: contiguous pointers and workspace zero
print('alias_records', len(h.ledger.report()), 'ptr_x', h.hcm.bi.data_ptr())
# timing of single kernel M=3 (no allreduce)
def timeit(fn, n=50, warm=8):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); e0=torch.cuda.Event(True); e1=torch.cuda.Event(True); e0.record()
    for _ in range(n): fn()
    e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1)*1000.0/n
print('kernel_us_M%d' % M, round(timeit(lambda: h.run(res, attn, inj)), 1))
cp.close()
