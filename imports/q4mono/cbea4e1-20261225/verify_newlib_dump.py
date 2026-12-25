import os, sys, ctypes, glob, re, time, torch
sys.path.insert(0, '/workspace/q4mono')
os.environ.setdefault('Q4_GEMV_SPLITK', '1')
os.environ.setdefault('Q4_GEMV_SPLITK_FUSED', '1')
os.environ.setdefault('Q4_GEMV_SPLITK_CG', '1')
os.environ.pop('Q4_MONO_DUMP_DIR', None)
os.environ.setdefault('Q4_MONO_SPLIT_LIB', '/workspace/q4mono/prod_mono_1225/exact_l3_build/libq4layersplit_moex6.so')
import real_weights as rw
import q4_mono_hybrid as hm
from scan_live_dump import prod_splitk, neq

MODEL = os.environ.get('Q4_MODEL', '/public/home/libaibai2/q4-release-dist/q4-release/q4home/qwen4_vllm/model_qwen4_exp')
dev = torch.device('cuda:0')


def run_ref_all(rec, packed):
    from vllm.models.qwen4_exp.amd.ops.hc import hc_combine_norm, hc_silu, hc_gate_mix
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        try_get_optimal_moe_config, _prepare_expert_assignment, invoke_fused_moe_triton_kernel)
    from vllm.triton_utils import tl
    from vllm_fl.dispatch import CachedOp, resolve_op
    from vllm_fl.ops.fused_moe.router import fused_topk as fl_fused_topk
    m = packed.moe
    hc = packed.hc_mlp
    M = int(rec['M'])
    res = rec['res'].to(dev).contiguous()
    attn = rec['attn'].to(dev).contiguous()
    inj = rec['inj'].to(dev).contiguous()
    ro_p, xn_p = hc_combine_norm(res, attn, inj, hc.norm, 1e-6, 4)
    down_p = prod_splitk(xn_p, hc.w_down)
    lora_p = down_p[:, :256]
    inj_p = down_p[:, 256:260]
    lora_s = hc_silu(lora_p, 4)
    torch.cuda.synchronize()
    gate_up_p = prod_splitk(lora_s, hc.w_up)
    bi_p = hc_gate_mix(xn_p, gate_up_p, 4)
    torch.cuda.synchronize()
    x = bi_p.clone()
    logits_b = prod_splitk(x, m.w_router)
    try:
        tw, ti, te = fl_fused_topk(hidden_states=x, gating_output=logits_b, topk=8, renormalize=True)
    except Exception:
        tw = torch.empty((M, 8), dtype=torch.float32, device=dev)
        ti = torch.empty((M, 8), dtype=torch.int32, device=dev)
        te = torch.empty((M, 8), dtype=torch.int32, device=dev)
        ops.topk_softmax(tw, ti, te, logits_b, True)
    torch.cuda.synchronize()
    w1 = m.w13
    w2 = m.w2
    config = try_get_optimal_moe_config(w1.size(), w2.size(), 8, None, M)
    sorted_ids, expert_ids, npost = _prepare_expert_assignment(ti, config, M, 8, w1.shape[0], None)
    cache1 = torch.empty((M, 8, 512), dtype=torch.bfloat16, device=dev)
    invoke_fg = resolve_op('invoke_fused_moe_triton_kernel')
    invoke_fg(x, w1, cache1, None, None, None, sorted_ids, expert_ids, npost,
              False, 8, config, tl.bfloat16, False, False, False, False, False)
    torch.cuda.synchronize()
    _silu = resolve_op('silu_and_mul')
    act = lambda t: _silu(None, t)
    cache2 = act(cache1.view(-1, 512)).contiguous()
    torch.cuda.synchronize()
    cache3 = torch.empty((M, 8, 2048), dtype=torch.bfloat16, device=dev)
    invoke_fg(cache2, w2, cache3, None, None, tw, sorted_ids, expert_ids, npost,
              True, 1, config, tl.bfloat16, False, False, False, False, False)
    torch.cuda.synchronize()
    routed_out = torch.empty((M, 2048), dtype=torch.bfloat16, device=dev)
    CachedOp('moe_sum')(cache3, routed_out)
    torch.cuda.synchronize()
    gu_s = prod_splitk(x, m.w13_s)
    gu_s_act = act(gu_s).contiguous()
    down_s = prod_splitk(gu_s_act, m.w2_s)
    gate_s = prod_splitk(x, m.wgate_s)
    shared_out = torch.sigmoid(gate_s) * down_s
    torch.cuda.synchronize()
    final_ref = shared_out + routed_out
    return {
        'ro': ro_p, 'xn': xn_p, 'inj': inj_p, 'bi': bi_p,
        'logits': logits_b, 'wt': tw, 'ti': ti, 'H': cache1,
        'gu': cache2, 'Hs': gu_s, 'gus': gu_s_act, 'sg_gate': gate_s,
        'out': final_ref, 'res': res, 'attn': attn, 'inj_in': inj,
    }


def make_fake(packed):
    m = packed.moe
    hc = packed.hc_mlp
    fake_mlp = type('F', (), {})()
    fake_mlp.routed_experts = type('R', (), {'w13_weight': m.w13, 'w2_weight': m.w2})()
    fake_mlp.gate = type('G', (), {'weight': m.w_router})()
    se = type('S', (), {})()
    se.gate_up_proj = type('GU', (), {'weight': m.w13_s})()
    se.down_proj = type('D', (), {'weight': m.w2_s})()
    se.expert_gate = type('E', (), {'weight': m.wgate_s})()
    fake_mlp._shared_experts = type('W', (), {'_layer': se})()
    mlp_wrapper = type('B', (), {'experts': fake_mlp})()
    fake_hc = type('H', (), {})()
    fake_hc.hc_norm = type('N', (), {'weight': hc.norm})()
    fake_hc.input_mix_weight_down_block_inject = type('D', (), {'weight': hc.w_down})()
    fake_hc.input_mix_weight_up = type('U', (), {'weight': hc.w_up})()
    return mlp_wrapper, fake_hc


def main():
    dumpdir = sys.argv[1] if len(sys.argv) > 1 else '/workspace/q4mono/prod_mono_1225/live_dump'
    only_c = os.environ.get('SCAN_C', '')
    pat = os.path.join(dumpdir, 'r*_L*_c*.pt')
    files = sorted(glob.glob(pat), key=lambda p: [int(x) for x in re.findall(r'[rLc](\d+)', os.path.basename(p))])
    if only_c:
        files = [p for p in files if os.path.basename(p).endswith(f'_c{only_c}.pt')]
    layers = sorted(set(int(re.search(r'_L(\d+)_', os.path.basename(p)).group(1)) for p in files))
    print(f'VERIFY_NEWLIB {len(files)} dumps layers={layers} c={only_c or "all"} lib={os.environ.get("Q4_MONO_SPLIT_LIB")}', flush=True)
    cp = rw.Checkpoint(MODEL)
    local_refs = {}
    new_local = {}
    diff_files = []
    changed_new_vs_old = []
    for layer in layers:
        t0 = time.time()
        packs = {}
        for rank in (0, 1):
            packs[rank] = rw.pack_mtp_layer(cp, rank, tp=2, device=dev) if layer == 40 else rw.pack_layer(cp, layer, rank, tp=2, device=dev)
        lfiles = [p for p in files if f'_L{layer}_' in os.path.basename(p)]
        for p in lfiles:
            rec = torch.load(p, map_location='cpu')
            rank = int(rec['rank'])
            M = int(rec['M'])
            base = os.path.basename(p).replace('.pt', '')
            try:
                ref = run_ref_all(rec, packs[rank])
                mlp_w, hc_w = make_fake(packs[rank])
                mc = hm.HybridMoE(layer, mlp_w, hc_w, dev, rank, max_m=4)
                ro_n, out_n, inj_n = mc.run(ref['res'], ref['attn'], ref['inj_in'])
                torch.cuda.synchronize()
                # save local new output for allreduce check
                new_local[base] = out_n.detach().cpu().clone()
                # local reference final for allreduce
                local_refs[base] = ref['out'].detach().cpu().clone()
                checks = {
                    'hc_ro': neq(ro_n, ref['ro']),
                    'hc_xn': neq(mc.hcm.xn[:M], ref['xn']),
                    'hc_inj': neq(inj_n, ref['inj']),
                    'hc_bi': neq(mc.hcm.bi[:M], ref['bi']),
                    'router_logits_rounded': neq(mc.mws.logits[:M].to(torch.bfloat16), ref['logits']),
                    'router_wt': neq(mc.mws.wt[:M * 8].reshape(M, 8), ref['wt']),
                    'router_ids': '' if torch.equal(mc.mws.eid[:M * 8].reshape(M, 8).long(), ref['ti'].long()) else 'MISMATCH',
                    'routed_H': neq(mc.mws.H[:M * 8].reshape(M * 8, 512), ref['H'].reshape(M * 8, 512)),
                    'routed_gu': neq(mc.mws.gu[:M * 8].reshape(M * 8, 256), ref['gu']),
                    'shared_Hs': neq(mc.mws.Hs[:M], ref['Hs']),
                    'shared_gus': neq(mc.mws.gus[:M], ref['gus']),
                    'shared_sg': neq(mc.mws.sg[:M].reshape(M).to(torch.bfloat16), torch.sigmoid(ref['sg_gate']).reshape(M).to(torch.bfloat16)),
                    'out_local': neq(out_n, ref['out']),
                }
                bad = {k: v for k, v in checks.items() if v}
                # also record which old-vs-new fields changed (expected L2/L6/L33 bi -> downstream, now fixed)
                old_diff = {}
                for k, oldk in [('hc_bi', 'bi'), ('out_local', 'out')]:
                    if oldk in rec:
                        d = neq(rec[oldk].to(dev), {'hc_bi': mc.hcm.bi[:M], 'out_local': out_n}[k])
                        if d:
                            old_diff[k] = d
                if bad:
                    diff_files.append(p)
                    print(f'{base}: DIFF ' + ' | '.join(f'{k}:{v}' for k, v in bad.items()), flush=True)
                else:
                    print(f'{base}: EXACT' + ((' | new_vs_old ' + ' '.join(f'{k}:{v}' for k, v in old_diff.items())) if old_diff else ''), flush=True)
                del mc
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f'{base}: ERROR {type(e).__name__}: {e}', flush=True)
                diff_files.append(p)
            del rec
            torch.cuda.empty_cache()
        del packs
        torch.cuda.empty_cache()
        print(f'-- layer {layer} done {time.time()-t0:.1f}s', flush=True)
    # allreduce cross-check of new mono local outputs against production live allreduce output
    for base, fin in sorted(new_local.items()):
        m = re.match(r'r(\d)_(L\d+)_(c\d+)', base)
        if not m or m.group(1) != '0':
            continue
        peer = f'r1_{m.group(2)}_{m.group(3)}'
        if peer not in new_local:
            continue
        p0 = os.path.join(dumpdir, base + '.pt')
        p1 = os.path.join(dumpdir, peer + '.pt')
        o0 = torch.load(p0, map_location='cpu')['out']
        o1 = torch.load(p1, map_location='cpu')['out']
        s_new = new_local[base] + new_local[peer]
        s_ref = local_refs[base] + local_refs[peer]
        dd_new = neq(o0, s_new)
        dd_ref = neq(o0, s_ref)
        print(f'ALLREDUCE {base.split("_", 1)[1]} NEW:{("EXACT" if not dd_new else "DIFF " + dd_new)} REF:{("EXACT" if not dd_ref else "DIFF " + dd_ref)} ranks_equal={bool(torch.equal(o0, o1))}', flush=True)
    print('DONE diff_files', len(diff_files), flush=True)


if __name__ == '__main__':
    main()