"""Single-layer real BF16 weights: compare mono MLP-half intermediates against production base1220 ops.
Run with base1220 venv python; base service on 8117 stays untouched."""
import os, sys, ctypes, json, torch
sys.path.insert(0, '/workspace/q4mono')
os.environ.setdefault('Q4_MONO_SPLIT_LIB', '/workspace/q4mono/prod_mono_1225/frozen/libq4layersplit_prod.so')
os.environ.setdefault('Q4_GEMV_SPLITK','1'); os.environ.setdefault('Q4_GEMV_SPLITK_FUSED','1'); os.environ.setdefault('Q4_GEMV_SPLITK_CG','1')
import real_weights as rw, q4_mono_hybrid as hm
print('STAGE imports done', flush=True)

def stats(name, got, ref):
    a = got.reshape(-1); b = ref.reshape(-1)
    if a.numel() != b.numel():
        print(f'{name}: SHAPE got={tuple(got.shape)} ref={tuple(ref.shape)}'); return
    eq = (a.view(torch.int16) == b.view(torch.int16)) if got.dtype==torch.bfloat16 else (a==b)
    neq = (~eq).nonzero(as_tuple=False)
    d = (got.float()-ref.float()).abs()
    print(f'{name}: shape={tuple(got.shape)} exact={float(eq.float().mean()):.6f} neq={int((~eq).sum())} max_abs={float(d.max()):.6g} mean_abs={float(d.mean()):.6g}', end='')
    if neq.numel():
        i = int(neq[0]); print(f' first_idx={i} got={float(a[i].float()):.9g} ref={float(b[i].float()):.9g}')
    else: print(' first_idx=none')

def prod_splitk_down(x, w):
    from vllm.models.qwen4_exp.amd.low_latency_gemm import _load_library
    lib = _load_library(); K=w.shape[1]; N=w.shape[0]; M=x.shape[0]
    split=ctypes.c_int(); kper=ctypes.c_int()
    rc=lib.q4_gemv_splitk_plan(K,N,ctypes.byref(split),ctypes.byref(kper)); assert rc==0
    scratch=torch.empty((split.value*16*N,),dtype=torch.float32,device=x.device)
    counters=torch.zeros(((N+7)//8,),dtype=torch.int32,device=x.device)
    out=torch.empty((M,N),dtype=x.dtype,device=x.device)
    stream=ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
    rc=lib.q4_gemv_bf16_nt_splitk_fused_cg(x.data_ptr(), w.data_ptr(), out.data_ptr(), scratch.data_ptr(), counters.data_ptr(), M, K, N, stream)
    assert rc==0, rc
    torch.cuda.synchronize()
    return out, split.value, kper.value

MODEL = os.environ.get('Q4_MODEL', '/public/home/libaibai2/q4-release-dist/q4-release/q4home/qwen4_vllm/model_qwen4_exp')
dev = torch.device('cuda:0')
cp = rw.Checkpoint(MODEL); layer=int(os.environ.get('Q4_LAYER','0')); rank=int(os.environ.get('Q4_RANK','0')); M=int(os.environ.get('Q4_M','3'))
packed = (rw.pack_mtp_layer(cp, rank, tp=2, device=dev) if layer == 40 else rw.pack_layer(cp, layer, rank, tp=2, device=dev)); m = packed.moe
print('STAGE pack_layer done', flush=True)
fake_mlp = type('FakeMoERunner', (), {})()
fake_mlp.routed_experts = type('FakeRouted', (), {'w13_weight': m.w13, 'w2_weight': m.w2})()
fake_mlp.gate = type('FakeGate', (), {'weight': m.w_router})()
se = type('FakeShared', (), {})(); se.gate_up_proj = type('FakeGateUp', (), {'weight': m.w13_s})(); se.down_proj = type('FakeDown', (), {'weight': m.w2_s})(); se.expert_gate = type('FakeExpertGate', (), {'weight': m.wgate_s})()
fake_mlp._shared_experts = type('FakeWrap', (), {'_layer': se})()
fake_mlp_wrapper = type('FakeSparseBlock', (), {'experts': fake_mlp})()
hc = packed.hc_mlp
fake_hc = type('FakeHC', (), {})(); fake_hc.hc_norm = type('FakeNorm', (), {'weight': hc.norm})(); fake_hc.input_mix_weight_down_block_inject = type('FakeDown', (), {'weight': hc.w_down})(); fake_hc.input_mix_weight_up = type('FakeUp', (), {'weight': hc.w_up})()
h = hm.HybridMoE(layer, fake_mlp_wrapper, fake_hc, dev, rank, max_m=4)
print('STAGE HybridMoE ready; calling run', flush=True)
torch.manual_seed(1234 + layer*17 + rank)
res = (torch.randn(M,8192,device=dev)*0.5).to(torch.bfloat16).contiguous()
attn = (torch.randn(M,2048,device=dev)*0.5).to(torch.bfloat16).contiguous()
inj = (torch.randn(M,4,device=dev)*0.2).to(torch.bfloat16).contiguous()
ro, out, inj_out = h.run(res, attn, inj); torch.cuda.synchronize()
print('mono rc', h._last_rc, 'calls', h._calls, 'alias', len(h.ledger.report()))

# Production: import actual base ops.
from vllm.models.qwen4_exp.amd.ops.hc import hc_combine_norm, hc_silu
from vllm.models.qwen4_exp.amd.ops.hc_fused import hc_up_gate_mix
ro_p, xn_p = hc_combine_norm(res, attn, inj, hc.norm, 1e-6, 4)
torch.cuda.synchronize()
stats('hc_ro', h.hcm.ro[:M], ro_p)
stats('hc_xn', h.hcm.xn[:M], xn_p)
print('prod hc_combine_norm ok; ro', tuple(ro_p.shape), 'xn', tuple(xn_p.shape))

down_p, split, kper = prod_splitk_down(xn_p, hc.w_down)
lora_p = down_p[:, :256]; inj_p = down_p[:, 256:260]
print('prod down split', split, 'kper', kper, 'shape', tuple(down_p.shape))
stats('hc_inj_prod_vs_mono', h.hcm.inj[:M], inj_p)
lora_s = hc_silu(lora_p, 4); torch.cuda.synchronize()
stats('hc_lora_silu', h.hcm.lora[:M], lora_s)
stats('hc_lora_silu_vs_down', lora_s, lora_p)
# Also compute exact prod silu formula in torch fp32 to separate sigmoid impl
x0 = (lora_p.float() / 4.0); lora_t=(x0 * torch.sigmoid(x0)).to(torch.bfloat16)
stats('hc_lora_torchsilu', h.hcm.lora[:M], lora_t)
bi_p = hc_up_gate_mix(lora_s, hc.w_up, xn_p, 4); torch.cuda.synchronize()
print('prod hc_silu+up_gate_mix ok; bi_p', None if bi_p is None else tuple(bi_p.shape))
if bi_p is not None:
    stats('hc_bi', h.hcm.bi[:M], bi_p)
    stats('hc_ro_tuple', ro, ro_p)
    stats('hc_inj_tuple', inj_out, inj_p)

# Torch fallback block_input merely for context
lora_f = (lora_p.float() * torch.sigmoid(lora_p.float())).to(torch.bfloat16)
gate_f = (lora_f.float() @ hc.w_up.float().t())
xx = xn_p.view(M,4,2048).float(); gg = gate_f.view(M,4,2048)
bi_t = (torch.sigmoid(gg)*xx).mean(1).to(torch.bfloat16)
if bi_p is not None: stats('hc_bi_vs_torch', bi_p, bi_t)

# ===== Production MoE/Shared exact reference (base1220 ops) =====
from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.fused_moe import (
    try_get_optimal_moe_config, _prepare_expert_assignment,
    invoke_fused_moe_triton_kernel)
from vllm.triton_utils import tl
from vllm_fl.dispatch import CachedOp, resolve_op

def prod_splitk(x, w):
    from vllm.models.qwen4_exp.amd.low_latency_gemm import _load_library
    lib = _load_library(); K=w.shape[1]; N=w.shape[0]; M=x.shape[0]
    split=ctypes.c_int(); kper=ctypes.c_int()
    rc=lib.q4_gemv_splitk_plan(K,N,ctypes.byref(split),ctypes.byref(kper)); assert rc==0
    scratch=torch.empty((split.value*16*N,),dtype=torch.float32,device=x.device)
    counters=torch.zeros(((N+7)//8,),dtype=torch.int32,device=x.device)
    out=torch.empty((M,N),dtype=x.dtype,device=x.device)
    stream=ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
    rc=lib.q4_gemv_bf16_nt_splitk_fused_cg(x.data_ptr(), w.data_ptr(), out.data_ptr(), scratch.data_ptr(), counters.data_ptr(), M, K, N, stream)
    assert rc==0, rc
    torch.cuda.synchronize()
    return out, split.value, kper.value

x = h.hcm.bi[:M].clone()
# 1) router production: splitK gate -> bf16 logits; topk_softmax
logits_b, rsplit, rkper = prod_splitk(x, m.w_router)
print('prod router split', rsplit, rkper, 'logits dtype', logits_b.dtype)
from vllm_fl.ops.fused_moe.router import fused_topk as fl_fused_topk
from vllm_fl.dispatch import resolve_op
print('topk op resolved:', resolve_op('topk_softmax'))
try:
    tw, ti, te = fl_fused_topk(hidden_states=x, gating_output=logits_b, topk=8, renormalize=True)
except Exception as _e:
    print('fl_fused_topk failed:', type(_e).__name__, _e)
    tw = torch.empty((M,8), dtype=torch.float32, device=dev)
    ti = torch.empty((M,8), dtype=torch.int32, device=dev)
    te = torch.empty((M,8), dtype=torch.int32, device=dev)
    ops.topk_softmax(tw, ti, te, logits_b, True)
torch.cuda.synchronize()
print('prod tw', tw.tolist(), 'ti', ti.tolist())
torch.save({'logits': logits_b.detach().cpu(), 'tw': tw.detach().cpu(), 'ti': ti.detach().cpu()}, '/workspace/q4mono/prod_mono_1225/moe_exact1/router_dbg.pt')
stats('router_logits_bf16prod_vs_mono_rounded', logits_b, h.mws.logits[:M].to(torch.bfloat16))
print('router ids match', bool(torch.equal(ti.long(), h.mws.eid[:M*8].view(M,8).long())),
      'wt max_abs', float((tw - h.mws.wt[:M*8].view(M,8)).abs().max()))
if not torch.equal(ti.long(), h.mws.eid[:M*8].view(M,8).long()):
    print('prod ids', ti.tolist()); print('mono ids', h.mws.eid[:M*8].view(M,8).long().tolist())

# 1b) production TritonExpertsFL.apply first tries moe_modular_attempt (custom HIP MoE)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.models.qwen4_exp.amd.ops import moe_modular, moe_fused
custom_out = None
try:
    custom_out = moe_modular.moe_modular_attempt(
        hidden=x, w1=m.w13, w2=m.w2, topk_weights=tw, topk_ids=ti,
        activation=MoEActivation.SILU, global_num_experts=256, expert_map=None,
        apply_router_weight_on_input=False)
    torch.cuda.synchronize()
    print('moe_modular_attempt ->', None if custom_out is None else tuple(custom_out.shape))
except Exception as _e:
    import traceback; traceback.print_exc()
print('moe_modular stats', moe_modular._STATS, 'moe_fused stats', moe_fused._STATS)
if custom_out is not None:
    stats('mono_out_partial_vs_custom_modular', h.mws.out[:M], custom_out)

# 2) routed experts production Triton fused_moe kernels
w1 = m.w13; w2 = m.w2
config = try_get_optimal_moe_config(w1.size(), w2.size(), 8, None, M)
print('moe config', config)
sorted_ids, expert_ids, npost = _prepare_expert_assignment(ti, config, M, 8, w1.shape[0], None)
cache1 = torch.empty((M,8,512), dtype=torch.bfloat16, device=dev)
invoke_fg = resolve_op('invoke_fused_moe_triton_kernel')
invoke_fg(x, w1, cache1, None, None, None, sorted_ids, expert_ids, npost,
    False, 8, config, tl.bfloat16, False, False, False, False, False)
torch.cuda.synchronize()
_hneq=0; _hfirst=None; _gneq=0; _gfirst=None
for s in range(M*8):
    mi=s//8; j=s%8
    a=h.mws.H[s]; b=cache1[mi,j]
    neq=int((a.view(torch.int16)!=b.view(torch.int16)).sum())
    if neq and _hfirst is None: _hfirst=(s,int((a.view(torch.int16)!=b.view(torch.int16)).nonzero()[0]))
    _hneq+=neq
print(f'routed_H ALL slots total_neq={_hneq} first={_hfirst}')

try:
    _eid_cpu = h.mws.eid[:M*8].reshape(M,8).to(torch.int64).cpu()
    _w13_used = w1[_eid_cpu.reshape(-1)].cpu()
    torch.save({'x': x.detach().cpu(), 'eid': _eid_cpu, 'w13_used': _w13_used,
                'cache1': cache1.detach().cpu(), 'H_mono': h.mws.H[:M*8].view(M,8,512).cpu()},
               '/workspace/q4mono/prod_mono_1225/moe_exact1/mmac_probe_inputs.pt')
    print('saved mmac_probe_inputs.pt')
except Exception as _e:
    import traceback; traceback.print_exc()
_silu = resolve_op('silu_and_mul'); act = lambda t: _silu(None, t)
print('invoke resolve', resolve_op('invoke_fused_moe_triton_kernel')); print('moe_sum resolve', resolve_op('moe_sum'))
cache2 = act(cache1.view(-1, 512)).contiguous()
torch.cuda.synchronize()
for s in range(M*8):
    a=h.mws.gu[s]; b=cache2[s]
    neq=int((a.view(torch.int16)!=b.view(torch.int16)).sum())
    if neq and _gfirst is None: _gfirst=(s,int((a.view(torch.int16)!=b.view(torch.int16)).nonzero()[0]))
    _gneq+=neq
print(f'routed_gu ALL slots total_neq={_gneq} first={_gfirst}')
cache3 = torch.empty((M,8,2048), dtype=torch.bfloat16, device=dev)
invoke_fg(cache2, w2, cache3, None, None, tw, sorted_ids, expert_ids, npost,
    True, 1, config, tl.bfloat16, False, False, False, False, False)
torch.cuda.synchronize()
routed_out = torch.empty((M,2048), dtype=torch.bfloat16, device=dev)
CachedOp('moe_sum')(cache3, routed_out)
torch.cuda.synchronize()
print('prod routed/out ready; cache3 slot0 vs cache3_bf16sum?')

# 3) shared expert production: splitK gate_up -> SiluAndMul -> splitK down; splitK gate -> sigmoid * down
gu_s, gsplit, gkper = prod_splitk(x, m.w13_s)
gu_s_act = act(gu_s).contiguous()
down_s, dsplit, dkper = prod_splitk(gu_s_act, m.w2_s)
gate_s, g2split, g2kper = prod_splitk(x, m.wgate_s)
shared_out = torch.sigmoid(gate_s) * down_s
torch.cuda.synchronize()
print('shared splits', gsplit, gkper, dsplit, dkper, g2split, g2kper, 'shapes', tuple(gu_s.shape), tuple(down_s.shape), tuple(gate_s.shape))
stats('shared_Hs', h.mws.Hs[:M], gu_s)
stats('shared_gu_s', h.mws.gus[:M], gu_s_act)
sg_ref = torch.sigmoid(gate_s).reshape(-1)
stats('shared_sg_fp32_mono_vs_bf16ref', h.mws.sg[:M], sg_ref)
stats('shared_sg_mono_rounded_bf16_vs_ref', h.mws.sg[:M].to(torch.bfloat16), sg_ref)
xgate = gate_s.float(); sig_exp = (1.0/(1.0+torch.exp(-xgate))).to(torch.bfloat16)
stats('shared_sg_torch_exp_formula', sig_exp.reshape(-1), sg_ref)
stats('routed_out_prod', routed_out, routed_out)
stats('shared_out_prod', shared_out, shared_out)
final_ref = shared_out + routed_out
stats('final_pre_allreduce_triton', h.mws.out[:M], final_ref)
if custom_out is not None:
    pass
# ===== reference epilogue formula validation =====
r_manual = cache3.float().sum(dim=1).to(torch.bfloat16)
stats('routed_sum_manual_vs_ref', r_manual, routed_out)
sig_ref = torch.sigmoid(gate_s)
s_manual = (sig_ref.float() * down_s.float()).to(torch.bfloat16)
stats('shared_mul_manual_vs_ref', s_manual, shared_out)
f_manual = (shared_out.float() + routed_out.float()).to(torch.bfloat16)
stats('final_add_manual_vs_ref', f_manual, final_ref)
# Candidate router softmax from bf16 logits
lg = logits_b.float()
mx = lg.max(dim=1, keepdim=True).values
ex = torch.exp(lg - mx)
sm = ex / (ex.sum(dim=1, keepdim=True) + 1e-8)
vals, idx = torch.topk(sm, 8, dim=1)
norm = vals.sum(dim=1, keepdim=True) + 1e-8
w_cand = vals / norm
print('cand ids match', bool(torch.equal(idx.int(), ti.int())), 'w_exact', int((w_cand==tw).sum()), '/', tw.numel(), 'max_abs', float((w_cand-tw).abs().max()))
# Compare mono weights to cand
wm = h.mws.wt[:M*8].view(M,8)
print('mono vs cand w exact', int((wm==w_cand).sum()), '/', tw.numel(), 'max_abs', float((wm-w_cand).abs().max()))
print('mono vs prod w exact', int((wm==tw).sum()), '/', tw.numel(), 'max_abs', float((wm-tw).abs().max()))
print('cand w row0', w_cand[0].tolist())
# ===== isolate topk weight effect =====
cache3_wm = torch.empty_like(cache3)
invoke_fg(cache2, w2, cache3_wm, None, None, wm.contiguous(), sorted_ids, expert_ids, npost,
    True, 1, config, tl.bfloat16, False, False, False, False, False)
routed_wm = torch.empty_like(routed_out)
CachedOp('moe_sum')(cache3_wm, routed_wm)
torch.cuda.synchronize()
stats('final_using_mono_tw_only', shared_out + routed_wm, final_ref)
stats('routed_using_mono_tw_only', routed_wm, routed_out)

# ===== isolate mono upstream (H/gu) vs mono down =====
monoH = h.mws.H[:M*8].view(M,8,512).contiguous()
monoGU = h.mws.gu[:M*8].view(M*8,256).contiguous()
cache3_mgu = torch.empty_like(cache3)
invoke_fg(monoGU, w2, cache3_mgu, None, None, tw, sorted_ids, expert_ids, npost,
    True, 1, config, tl.bfloat16, False, False, False, False, False)
routed_mgu = torch.empty_like(routed_out)
CachedOp('moe_sum')(cache3_mgu, routed_mgu)
torch.cuda.synchronize()
final_mgu = shared_out + routed_mgu
stats('final_mono_gu_prod_down_vs_mono', h.mws.out[:M], final_mgu)
stats('final_mono_gu_prod_down_vs_ref', final_mgu, final_ref)
stats('routed_mono_gu_prod_down_vs_prod', routed_mgu, routed_out)
monoH_act = act(monoH.view(-1,512)).contiguous()
stats('act_monoH_vs_monoGU', monoH_act, monoGU)
if layer == 40:
    _eid_dn = h.mws.eid[:M*8].reshape(M,8).to(torch.int64).cpu()
    torch.save({'x': monoGU.cpu(), 'eid': _eid_dn, 'w2_used': w2[_eid_dn.reshape(-1)].cpu(),
                'cache3': cache3.cpu(), 'tw': tw.cpu(), 'M': M},
               '/workspace/q4mono/prod_mono_1225/moe_exact1/down_probe_inputs.pt')
    print('saved down_probe_inputs.pt', tuple(monoGU.shape), tuple(cache3.shape))

cache3_mh = torch.empty_like(cache3)
invoke_fg(monoH_act, w2, cache3_mh, None, None, tw, sorted_ids, expert_ids, npost,
    True, 1, config, tl.bfloat16, False, False, False, False, False)
routed_mh = torch.empty_like(routed_out)
CachedOp('moe_sum')(cache3_mh, routed_mh)
torch.cuda.synchronize()
final_mh = shared_out + routed_mh
stats('final_monoH_prod_down_vs_mono', h.mws.out[:M], final_mh)
stats('final_monoH_prod_down_vs_ref', final_mh, final_ref)

# ===== candidate softmax reduction orders =====
def softmax_candidate(sum_mode, exp_mode):
    lg = logits_b.float()
    mx = lg.max(dim=1, keepdim=True).values
    if exp_mode == 'exp': ee = torch.exp(lg - mx)
    elif exp_mode == 'exp2': ee = torch.exp2((lg - mx) * torch.tensor(1.4426950408889634, dtype=torch.float32, device=lg.device))
    elif exp_mode == 'exp2f':
        ee = torch.exp2(((lg - mx) * torch.tensor(1.4426950408889634, dtype=torch.float32, device=lg.device)).float())
    e4 = ee.view(M, 64, 4)
    if sum_mode == 'torch':
        sm_sum = ee.sum(dim=1, keepdim=True)
    else:
        v = ((e4[:,:,0] + e4[:,:,1]) + e4[:,:,2]) + e4[:,:,3]  # [M,64]
        if sum_mode == 'down':
            for d in [32,16,8,4,2,1]:
                v = v + torch.cat([v[:, d:], torch.zeros((M, d), device=v.device, dtype=v.dtype)], dim=1)
            sm_sum = v[:, :1]
        elif sum_mode == 'xor':
            for d in [32,16,8,4,2,1]:
                idx = torch.arange(64, device=v.device) ^ d
                v = v + v[:, idx]
            sm_sum = v[:, :1]
        elif sum_mode == 'dpp':
            for d in [8,4,2,1]:
                old = v.clone()
                idx = torch.arange(64, device=v.device)
                src = torch.where(idx >= d, idx - d, torch.zeros_like(idx))
                v = torch.where(idx >= d, old[:, src] + old, old)
            idx = torch.arange(64, device=v.device)
            odd = ((idx >> 4) & 1) == 1
            src2 = torch.clamp((idx >> 4) * 16 - 1, min=0)
            v = torch.where(odd, v[:, src2] + v, v)
            v = v[:, 31:32] + v
            sm_sum = v[:, 63:64]
    sm = ee / (sm_sum + 1e-8)
    vals, idx = torch.topk(sm, 8, dim=1)
    w = vals / (vals.sum(dim=1, keepdim=True) + 1e-8)
    return w, idx

for smode in ['torch','down','xor','dpp']:
    for emode in ['exp','exp2']:
        w, idx = softmax_candidate(smode, emode)
        ok = bool(torch.equal(idx.int(), ti.int()))
        eq = int((w == tw).sum())
        print(f'softmax cand sum={smode:5s} exp={emode:5s} ids={ok} exact={eq}/24 max_abs={float((w-tw).abs().max()):.3g}')
print('DONE diag')
cp.close()
