"""Offline base1220 reference for live dumped HybridMoE inputs.
Usage: python -u analyze_live_dump.py <dump.pt> [rank_for_weights]
Loads checkpoint layer weights via real_weights.pack_layer/pack_mtp_layer and runs
base1220 production ops on the dumped residual/attn_out/inj, comparing every mono
workspace intermediate bitwise.
"""
import os, sys, ctypes, torch
sys.path.insert(0, '/workspace/q4mono')
os.environ.setdefault('Q4_GEMV_SPLITK','1'); os.environ.setdefault('Q4_GEMV_SPLITK_FUSED','1'); os.environ.setdefault('Q4_GEMV_SPLITK_CG','1')
import real_weights as rw

def stats(name, got, ref):
    got = got.detach().cpu().reshape(-1); ref = ref.detach().cpu().reshape(-1)
    if got.numel() != ref.numel():
        print(f'{name}: SHAPE got={tuple(got.shape)} ref={tuple(ref.shape)}'); return
    if got.dtype != ref.dtype:
        got = got.to(torch.float32); ref = ref.to(torch.float32)
    eq = (got.view(torch.int16) == ref.view(torch.int16)) if got.dtype == torch.bfloat16 else (got == ref)
    # allow bf16-vs-fp32 numeric exact compare after rounding fp32->bf16 when ref is fp32? caller handles
    neq = (~eq).nonzero(as_tuple=False)
    d = (got.float() - ref.float()).abs()
    print(f'{name}: exact={float(eq.float().mean()):.6f} neq={int((~eq).sum())} max_abs={float(d.max()):.6g} mean_abs={float(d.mean()):.6g}', end='')
    if neq.numel():
        i = int(neq[0]); print(f' first_idx={i} got={float(got[i].float()):.9g} ref={float(ref[i].float()):.9g}')
    else: print(' first_idx=none')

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

MODEL = os.environ.get('Q4_MODEL', '/public/home/libaibai2/q4-release-dist/q4-release/q4home/qwen4_vllm/model_qwen4_exp')
dev = torch.device('cuda:0')

def main():
    path = sys.argv[1]
    rec = torch.load(path, map_location='cpu')
    layer = int(rec['layer']); rank = int(rec['rank']); M = int(rec['M'])
    cp = rw.Checkpoint(MODEL)
    packed = rw.pack_mtp_layer(cp, rank, tp=2, device=dev) if layer == 40 else rw.pack_layer(cp, layer, rank, tp=2, device=dev)
    m = packed.moe; hc = packed.hc_mlp
    res = rec['res'].to(dev).contiguous()
    attn = rec['attn'].to(dev).contiguous()
    inj = rec['inj'].to(dev).contiguous()
    print(f'DUMP {path} layer={layer} rank={rank} M={M}', flush=True)

    from vllm.models.qwen4_exp.amd.ops.hc import hc_combine_norm, hc_silu, hc_gate_mix
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        try_get_optimal_moe_config, _prepare_expert_assignment, invoke_fused_moe_triton_kernel)
    from vllm.triton_utils import tl
    from vllm_fl.dispatch import CachedOp, resolve_op
    from vllm_fl.ops.fused_moe.router import fused_topk as fl_fused_topk

    ro_p, xn_p = hc_combine_norm(res, attn, inj, hc.norm, 1e-6, 4); torch.cuda.synchronize()
    down_p, split, kper = prod_splitk(xn_p, hc.w_down)
    lora_p = down_p[:, :256]; inj_p = down_p[:, 256:260]
    lora_s = hc_silu(lora_p, 4); torch.cuda.synchronize()
    gate_up_p, up_split, up_kper = prod_splitk(lora_s, hc.w_up)
    bi_p = hc_gate_mix(xn_p, gate_up_p, 4); torch.cuda.synchronize()
    print('prod hc up splitK plan split', up_split, 'kper', up_kper, 'bi shape', tuple(bi_p.shape), flush=True)

    stats('hc_ro', rec['ro'], ro_p.cpu())
    stats('hc_xn', rec['xn'], xn_p.cpu())
    stats('hc_inj', rec['inj_out'], inj_p.cpu())
    stats('hc_bi', rec['bi'], bi_p.cpu())

    x = bi_p.clone()
    logits_b, rsplit, rkper = prod_splitk(x, m.w_router)
    try:
        tw, ti, te = fl_fused_topk(hidden_states=x, gating_output=logits_b, topk=8, renormalize=True)
    except Exception as _e:
        print('fl_fused_topk failed:', type(_e).__name__, _e)
        tw = torch.empty((M,8), dtype=torch.float32, device=dev)
        ti = torch.empty((M,8), dtype=torch.int32, device=dev)
        te = torch.empty((M,8), dtype=torch.int32, device=dev)
        ops.topk_softmax(tw, ti, te, logits_b, True)
    torch.cuda.synchronize()
    lg_mono = rec['logits'].to(dev)
    if lg_mono.dtype == torch.bfloat16:
        stats('router_logits_bf16', lg_mono, logits_b)
    else:
        stats('router_logits_rounded', lg_mono.to(torch.bfloat16), logits_b)
    eid_mono = rec['eid'].to(dev).reshape(M, 8)
    wt_mono = rec['wt'].to(dev).reshape(M, 8)
    print('router ids match', bool(torch.equal(ti.long(), eid_mono.long())), 'wt max_abs', float((tw - wt_mono).abs().max()), 'wt exact', bool(torch.equal(tw.view(torch.int32), wt_mono.view(torch.int32))), flush=True)

    w1 = m.w13; w2 = m.w2
    config = try_get_optimal_moe_config(w1.size(), w2.size(), 8, None, M)
    sorted_ids, expert_ids, npost = _prepare_expert_assignment(ti, config, M, 8, w1.shape[0], None)
    cache1 = torch.empty((M,8,512), dtype=torch.bfloat16, device=dev)
    invoke_fg = resolve_op('invoke_fused_moe_triton_kernel')
    invoke_fg(x, w1, cache1, None, None, None, sorted_ids, expert_ids, npost,
        False, 8, config, tl.bfloat16, False, False, False, False, False)
    torch.cuda.synchronize()
    H_mono = rec['H'].to(dev).reshape(M*8, 512)
    stats('routed_H', H_mono, cache1.reshape(M*8, 512))
    _silu = resolve_op('silu_and_mul'); act = lambda t: _silu(None, t)
    cache2 = act(cache1.view(-1, 512)).contiguous(); torch.cuda.synchronize()
    gu_mono = rec['gu'].to(dev).reshape(M*8, 256)
    stats('routed_gu', gu_mono, cache2)
    cache3 = torch.empty((M,8,2048), dtype=torch.bfloat16, device=dev)
    invoke_fg(cache2, w2, cache3, None, None, tw, sorted_ids, expert_ids, npost,
        True, 1, config, tl.bfloat16, False, False, False, False, False)
    torch.cuda.synchronize()
    routed_out = torch.empty((M,2048), dtype=torch.bfloat16, device=dev)
    CachedOp('moe_sum')(cache3, routed_out); torch.cuda.synchronize()

    gu_s, gsplit, gkper = prod_splitk(x, m.w13_s)
    gu_s_act = act(gu_s).contiguous()
    down_s, dsplit, dkper = prod_splitk(gu_s_act, m.w2_s)
    gate_s, g2split, g2kper = prod_splitk(x, m.wgate_s)
    shared_out = torch.sigmoid(gate_s) * down_s
    torch.cuda.synchronize()
    stats('shared_Hs', rec['Hs'], gu_s.cpu())
    stats('shared_gus', rec['gus'], gu_s_act.cpu())
    sg_mono = rec['sg'].to(dev).reshape(M, 1)
    sg_ref = torch.sigmoid(gate_s)
    stats('shared_sg_bf16_vs_ref_bf16', sg_mono.to(torch.bfloat16), sg_ref.to(torch.bfloat16))
    final_ref = shared_out + routed_out
    import torch as _t
    tag = os.path.basename(path).replace('.pt','')
    refp = os.path.join(os.path.dirname(path), f'localref_{tag}.pt')
    _t.save({'layer': layer, 'rank': rank, 'M': M, 'final_local': final_ref.detach().cpu(), 'out_allreduce': rec['out'].detach().cpu(), 'path': path}, refp)
    print('saved_local_ref', refp, 'local_vs_allreduce_not_expected_equal', flush=True)
    # compare allreduce output against sum of both local refs if peer localref exists
    peerp = os.path.join(os.path.dirname(path), f'localref_r{1-rank}_L{layer}_c{tag.split("_c")[-1]}.pt')
    if os.path.exists(peerp):
        peer = _t.load(peerp, map_location='cpu')
        sum_ref = final_ref.detach().cpu() + peer['final_local']
        stats('final_allreduce_out_vs_sum_of_local_refs', rec['out'], sum_ref)
        print('allreduce_rank_outputs_equal', bool(_t.equal(rec['out'], peer['out_allreduce'])), 'peer_path', peerp)
    return layer, rank, final_ref

if __name__ == '__main__':
    main()