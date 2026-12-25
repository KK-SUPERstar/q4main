import os, sys, ctypes, glob, re, time, torch
sys.path.insert(0, '/workspace/q4mono')
os.environ.setdefault('Q4_GEMV_SPLITK','1'); os.environ.setdefault('Q4_GEMV_SPLITK_FUSED','1'); os.environ.setdefault('Q4_GEMV_SPLITK_CG','1')
import real_weights as rw
MODEL = os.environ.get('Q4_MODEL', '/public/home/libaibai2/q4-release-dist/q4-release/q4home/qwen4_vllm/model_qwen4_exp')
dev = torch.device('cuda:0')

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
    return out

def neq(got, ref):
    got = got.detach().cpu().reshape(-1); ref = ref.detach().cpu().reshape(-1)
    if got.numel() != ref.numel(): return f'SHAPE({got.numel()}vs{ref.numel()})'
    if got.dtype != ref.dtype:
        got = got.to(torch.float32); ref = ref.to(torch.float32)
    eq = (got.view(torch.int16) == ref.view(torch.int16)) if got.dtype == torch.bfloat16 else (got == ref)
    n = int((~eq).sum())
    if not n: return ''
    i = int((~eq).nonzero(as_tuple=False)[0])
    return f'neq={n} first={i} got={float(got[i].float()):.9g} ref={float(ref[i].float()):.9g}'

def run_ref(rec, packed):
    from vllm.models.qwen4_exp.amd.ops.hc import hc_combine_norm, hc_silu, hc_gate_mix
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        try_get_optimal_moe_config, _prepare_expert_assignment, invoke_fused_moe_triton_kernel)
    from vllm.triton_utils import tl
    from vllm_fl.dispatch import CachedOp, resolve_op
    from vllm_fl.ops.fused_moe.router import fused_topk as fl_fused_topk
    m = packed.moe; hc = packed.hc_mlp
    M = int(rec['M'])
    res = rec['res'].to(dev).contiguous(); attn = rec['attn'].to(dev).contiguous(); inj = rec['inj'].to(dev).contiguous()
    ro_p, xn_p = hc_combine_norm(res, attn, inj, hc.norm, 1e-6, 4)
    down_p = prod_splitk(xn_p, hc.w_down)
    lora_p = down_p[:, :256]; inj_p = down_p[:, 256:260]
    lora_s = hc_silu(lora_p, 4); torch.cuda.synchronize()
    gate_up_p = prod_splitk(lora_s, hc.w_up)
    bi_p = hc_gate_mix(xn_p, gate_up_p, 4); torch.cuda.synchronize()
    x = bi_p.clone()
    logits_b = prod_splitk(x, m.w_router)
    try:
        tw, ti, te = fl_fused_topk(hidden_states=x, gating_output=logits_b, topk=8, renormalize=True)
    except Exception:
        tw = torch.empty((M,8), dtype=torch.float32, device=dev)
        ti = torch.empty((M,8), dtype=torch.int32, device=dev)
        te = torch.empty((M,8), dtype=torch.int32, device=dev)
        ops.topk_softmax(tw, ti, te, logits_b, True)
    torch.cuda.synchronize()
    w1 = m.w13; w2 = m.w2
    config = try_get_optimal_moe_config(w1.size(), w2.size(), 8, None, M)
    sorted_ids, expert_ids, npost = _prepare_expert_assignment(ti, config, M, 8, w1.shape[0], None)
    cache1 = torch.empty((M,8,512), dtype=torch.bfloat16, device=dev)
    invoke_fg = resolve_op('invoke_fused_moe_triton_kernel')
    invoke_fg(x, w1, cache1, None, None, None, sorted_ids, expert_ids, npost,
        False, 8, config, tl.bfloat16, False, False, False, False, False)
    torch.cuda.synchronize()
    _silu = resolve_op('silu_and_mul'); act = lambda t: _silu(None, t)
    cache2 = act(cache1.view(-1, 512)).contiguous(); torch.cuda.synchronize()
    cache3 = torch.empty((M,8,2048), dtype=torch.bfloat16, device=dev)
    invoke_fg(cache2, w2, cache3, None, None, tw, sorted_ids, expert_ids, npost,
        True, 1, config, tl.bfloat16, False, False, False, False, False)
    torch.cuda.synchronize()
    routed_out = torch.empty((M,2048), dtype=torch.bfloat16, device=dev)
    CachedOp('moe_sum')(cache3, routed_out); torch.cuda.synchronize()
    gu_s = prod_splitk(x, m.w13_s)
    gu_s_act = act(gu_s).contiguous()
    down_s = prod_splitk(gu_s_act, m.w2_s)
    gate_s = prod_splitk(x, m.wgate_s)
    shared_out = torch.sigmoid(gate_s) * down_s
    torch.cuda.synchronize()
    final_ref = shared_out + routed_out
    res_d = {
      'hc_ro': neq(rec['ro'], ro_p), 'hc_xn': neq(rec['xn'], xn_p),
      'hc_inj': neq(rec['inj_out'], inj_p), 'hc_bi': neq(rec['bi'], bi_p),
      'router_logits_rounded': neq((rec['logits'].to(dev).to(torch.bfloat16) if rec['logits'].dtype!=torch.bfloat16 else rec['logits'].to(dev)), logits_b),
      'router_wt': neq(rec['wt'].to(dev).reshape(M,8), tw),
      'router_ids': '' if torch.equal(ti.long(), rec['eid'].to(dev).reshape(M,8).long()) else 'MISMATCH',
      'routed_H': neq(rec['H'].to(dev).reshape(M*8,512), cache1.reshape(M*8,512)),
      'routed_gu': neq(rec['gu'].to(dev).reshape(M*8,256), cache2),
      'shared_Hs': neq(rec['Hs'].to(dev), gu_s),
      'shared_gus': neq(rec['gus'].to(dev), gu_s_act),
      'shared_sg': neq(rec['sg'].to(dev).reshape(M).to(torch.bfloat16), torch.sigmoid(gate_s).reshape(M).to(torch.bfloat16)),
      'out': neq(rec['out'], final_ref),
    }
    return final_ref.detach().cpu(), res_d

def main():
    dumpdir = sys.argv[1] if len(sys.argv)>1 else '/workspace/q4mono/prod_mono_1225/live_dump'
    only_c = os.environ.get('SCAN_C','')
    pat = os.path.join(dumpdir, 'r*_L*_c*.pt')
    files = sorted(glob.glob(pat), key=lambda p: [int(x) for x in re.findall(r'[rLc](\d+)', os.path.basename(p))])
    if only_c:
        files = [p for p in files if os.path.basename(p).endswith(f'_c{only_c}.pt')]
    layers = sorted(set(int(re.search(r'_L(\d+)_', os.path.basename(p)).group(1)) for p in files))
    print(f'SCAN {len(files)} dumps layers={layers} c={only_c or "all"}', flush=True)
    cp = rw.Checkpoint(MODEL)
    local_refs = {}
    diff_files = []
    for layer in layers:
        t0=time.time()
        packs = {}
        for rank in (0,1):
            packs[rank] = rw.pack_mtp_layer(cp, rank, tp=2, device=dev) if layer==40 else rw.pack_layer(cp, layer, rank, tp=2, device=dev)
        lfiles = [p for p in files if f'_L{layer}_' in os.path.basename(p)]
        for p in lfiles:
            rec = torch.load(p, map_location='cpu')
            rank = int(rec['rank']); base = os.path.basename(p).replace('.pt','')
            try:
                final_ref, d = run_ref(rec, packs[rank])
                local_refs[base] = final_ref
                bad = {k:v for k,v in d.items() if v}
                if bad:
                    diff_files.append(p)
                    print(f'{base}: DIFF ' + ' | '.join(f'{k}:{v}' for k,v in bad.items()), flush=True)
                else:
                    print(f'{base}: EXACT', flush=True)
            except Exception as e:
                import traceback; traceback.print_exc()
                print(f'{base}: ERROR {type(e).__name__}: {e}', flush=True)
            del rec
        del packs
        torch.cuda.empty_cache()
        print(f'-- layer {layer} done {time.time()-t0:.1f}s', flush=True)
    # allreduce cross-check
    for base, fin in sorted(local_refs.items()):
        m = re.match(r'r(\d)_(L\d+)_(c\d+)', base)
        if not m: continue
        if m.group(1) != '0': continue
        peer = f'r1_{m.group(2)}_{m.group(3)}'
        if peer not in local_refs: continue
        p0 = os.path.join(dumpdir, base+'.pt'); p1 = os.path.join(dumpdir, peer+'.pt')
        o0 = torch.load(p0, map_location='cpu')['out']; o1 = torch.load(p1, map_location='cpu')['out']
        s = fin + local_refs[peer]
        dd = neq(o0, s)
        print(f'ALLREDUCE {m.group(2)} {m.group(3)}: ' + ('EXACT' if not dd else 'DIFF '+dd) + f' | ranks_equal={bool(torch.equal(o0,o1))}', flush=True)
    print('DONE diff_files', len(diff_files), flush=True)
if __name__ == '__main__':
    main()
