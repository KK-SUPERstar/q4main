#!/usr/bin/env python3
"""Analyze fresh l15 production FULL-graph decode trace + step ledger (2026-12-25)."""
import json, statistics, collections, re, os, sys

DIR = os.path.dirname(os.path.abspath(__file__))

def med(vals):
    vals = [v for v in vals if v is not None]
    return round(statistics.median(vals), 6) if vals else None

def pct(vals, p):
    vals = sorted(vals)
    if not vals: return None
    i = min(len(vals)-1, max(0, int(len(vals)*p)))
    return round(vals[i], 6)

def cat_name(name, cat):
    if cat == 'gpu_memcpy':
        if 'DtoD' in name: return 'DtoD_memcpy'
        if 'HtoD' in name: return 'HtoD_memcpy'
        if 'DtoH' in name: return 'DtoH_memcpy'
        return 'other_memcpy'
    if 'hc_moe_kernel' in name: return 'MoE_fused'
    if 'q4gemvsk::' in name: return 'Dense_GEMV'
    if 'ncclDevKernel' in name: return 'RCCL'
    if '_hc_' in name: return 'HC'
    if ('fused_sigmoid_gating_delta_rule' in name or '_causal_conv1d_update' in name
        or 'gated_norm_kernel' in name or 'CatArrayBatchedCopy' in name): return 'GDN_core'
    if ('_qsa_' in name or 'select_blocks_adaptive' in name): return 'QSA_core'
    if '_q4_head_lin_kernel' in name: return 'Target_LM_Head'
    if 'max_kernel' in name: return 'Draft_argmax'
    return 'Other_MiscPyTorch'

def summarize_events(ev):
    ks = sorted([e for e in ev if e.get('ph') == 'X' and e.get('cat') in ('kernel', 'gpu_memcpy')],
                key=lambda e: e['ts'])
    head_i = next(i for i,e in enumerate(ks) if '_q4_head_lin_kernel' in e['name'])
    # deterministic boundaries verified by name/sequence in both traces
    bounds = {'prep': (0, 37), 'target_40_layers': (38, 966),
              'head_verify': (967, 986), 'draft0': (987, 1064), 'draft1': (1065, 1136)}
    out = {'total_events': len(ks)}
    out['segments'] = {}
    for seg,(a,b) in bounds.items():
        s = ks[a:b+1]
        busy = sum(e['dur'] for e in s)
        span = s[-1]['ts'] + s[-1]['dur'] - s[0]['ts']
        gaps = sum(max(0.0, s[i]['ts'] - (s[i-1]['ts']+s[i-1]['dur'])) for i in range(1,len(s)))
        cc = collections.Counter(cat_name(e['name'], e['cat']) for e in s)
        out['segments'][seg] = {
            'first_index': a, 'last_index': b, 'events': len(s),
            'kernel_events': cc.get('Other_MiscPyTorch',0)+sum(v for k,v in cc.items() if k not in ('DtoD_memcpy','HtoD_memcpy','DtoH_memcpy','other_memcpy')),
            'memcpy_events': sum(v for k,v in cc.items() if k.endswith('_memcpy')),
            'busy_ms': round(busy/1000, 4), 'span_ms': round(span/1000, 4),
            'gaps_ms': round(gaps/1000, 4),
            'by_category_ms': {k: round(sum(e['dur'] for e in s if cat_name(e['name'],e['cat'])==k)/1000, 4) for k in sorted(cc)},
            'by_category_calls': dict(cc),
        }
    # target top operators
    t = ks[38:967]
    ag = collections.defaultdict(list)
    for e in t: ag[e['name']].append(e['dur'])
    out['target_top_ops'] = [
        {'name': n, 'calls': len(ds), 'total_ms': round(sum(ds)/1000,4),
         'mean_us': round(statistics.mean(ds),2), 'max_us': round(max(ds),2)}
        for n,ds in sorted(ag.items(), key=lambda kv:-sum(kv[1]))[:25]
    ]
    # whole-step categories
    allcat = collections.defaultdict(list)
    for e in ks: allcat[cat_name(e['name'],e['cat'])].append(e['dur'])
    out['whole_step_by_category'] = {
        k: {'calls': len(ds), 'total_ms': round(sum(ds)/1000,4),
            'mean_us': round(statistics.mean(ds),2), 'max_us': round(max(ds),2)}
        for k,ds in sorted(allcat.items(), key=lambda kv:-sum(kv[1]))
    }
    # duration histogram for target
    bins = [(0,6),(6,12),(12,30),(30,100),(100,1e9)]
    out['target_duration_hist'] = []
    for lo,hi in bins:
        ds = [e['dur'] for e in t if lo <= e['dur'] < hi]
        out['target_duration_hist'].append({'lo_us':lo,'hi_us':(None if hi>1e8 else hi),'calls':len(ds),'total_ms':round(sum(ds)/1000,4)})
    # per-layer implied
    out['target_per_layer'] = {
        'layers': 40, 'events_per_layer': round(len(t)/40,2),
        'busy_ms_per_layer': round(sum(e['dur'] for e in t)/1000/40,4),
        'moe_ms_per_layer': round(out['segments']['target_40_layers']['by_category_ms'].get('MoE_fused',0)/40,4),
        'outside_moe_ms_per_layer': round((out['segments']['target_40_layers']['by_category_ms'].get('MoE_fused',0), sum(e['dur'] for e in t)/1000/40)[1] - out['segments']['target_40_layers']['by_category_ms'].get('MoE_fused',0)/40,4),
    }
    return out

def summarize_ledger(path):
    recs = [json.loads(l) for l in open(path)]
    st = [r for r in recs if r.get('full_cg') and r.get('m') == 3 and 220 <= r.get('seq',0) <= 246]
    keys = ['step_gpu_ms','exec_gpu_ms','target_gpu_ms','sample_gpu_ms','head_gpu_ms','verify_gpu_ms',
            'propose_gpu_ms','draft0_gpu_ms','draft_next_gpu_ms','commit_gpu_ms','handoff_gpu_ms',
            'between_steps_gpu_ms','exec_host_us','sample_host_us','target_host_ms','prepare_inputs_host_ms',
            'prepare_attn_host_ms','preprocess_state_host_ms','slot_mappings_host_ms','attn_metadata_host_ms',
            'attn_build_host_ms','input_embeds_host_ms','model_inputs_host_ms','head_host_ms','verify_host_ms',
            'propose_host_ms','draft0_host_ms','draft_next_host_ms','commit_host_ms']
    out = {'steady_records': len(st), 'seq_range':[st[0]['seq'], st[-1]['seq']],
           'median': {k: med([r.get(k) for r in st]) for k in keys},
           'p10_p90_step_gpu_ms': [pct([r['step_gpu_ms'] for r in st],0.1), pct([r['step_gpu_ms'] for r in st],0.9)],
           'wall_ms_median': med([(r['sample_end_ns']-r['exec_begin_ns'])/1e6 for r in st]),
           'wall_ms_p90': pct([(r['sample_end_ns']-r['exec_begin_ns'])/1e6 for r in st],0.9),
          }
    un = [r['sample_host_us'] - 1000*sum((r.get(k) or 0) for k in ['head_host_ms','verify_host_ms','propose_host_ms','commit_host_ms']) for r in st]
    out['median']['sample_unaccounted_host_ms'] = round(med(un),3)
    # raw builder host fields
    builders = [k for k in st[0] if k.endswith('_host_ms') and ('.' in k)]
    out['builder_host_ms_median'] = {k: med([r.get(k) for r in st]) for k in sorted(builders)}
    return out

def main():
    tp0 = json.load(open(os.path.join(DIR,'mtp_step_trace_tp0_pid374960.json')))['traceEvents']
    tp1 = json.load(open(os.path.join(DIR,'mtp_step_trace_tp1_pid374961.json')))['traceEvents']
    summary = {
        'source': 'l15 BF16 TP2 production FULL_CUDAGRAPH decode, fresh capture 2026-12-25',
        'clean_bench_reference_l15_r2': {'tps_median':111.577,'tpot_mean_ms':8.962,'tokens_per_event_mean':2.125,'min_e2e_tps':55.395},
        'ledger_tp0': summarize_ledger(os.path.join(DIR,'step_tp0_pid374960.jsonl')),
        'ledger_tp1': summarize_ledger(os.path.join(DIR,'step_tp1_pid374961.jsonl')),
        'trace_tp0': summarize_events(tp0),
        'trace_tp1_sanity': {'total_events': len([e for e in tp1 if e.get('ph')=='X' and e.get('cat') in ('kernel','gpu_memcpy')])},
    }
    # MoE roofline estimate from config (h=2048, inter=512, topk=8, M=3, 256 experts, TP2 expert shard)
    h, inter, n_exp, topk, M = 2048, 512, 256, 8, 3
    bytes_per_expert = 3 * h * inter * 2
    unique_total = n_exp * (1 - ((n_exp-topk)/n_exp)**M)
    unique_rank = (n_exp/2) * (1 - ((n_exp/2 - topk/2)/(n_exp/2))**M)
    routed_bytes_rank = unique_rank * bytes_per_expert
    shared_full = 3 * h * 512 * 2
    shared_split_rank = shared_full/2
    moe_us = summary['trace_tp0']['target_top_ops'][0]['mean_us']  # hc_moe mean
    target_moe_ms = summary['trace_tp0']['segments']['target_40_layers']['by_category_ms']['MoE_fused']
    summary['roofline_estimate'] = {
        'config': {'hidden':h,'moe_intermediate':inter,'num_experts':n_exp,'topk':topk,'M':M,'shared_intermediate':512,'dtype':'BF16'},
        'expert_weight_bytes': bytes_per_expert,
        'expected_unique_experts_all_ranks': round(unique_total,2),
        'expected_unique_experts_per_rank_if_EP_shard': round(unique_rank,2),
        'routed_weight_bytes_per_rank_mb': round(routed_bytes_rank/1e6,2),
        'shared_weight_bytes_full_mb': round(shared_full/1e6,2),
        'shared_weight_bytes_per_rank_if_sharded_mb': round(shared_split_rank/1e6,2),
        'assumed_total_read_mb_per_rank_layer': round((routed_bytes_rank+shared_split_rank)/1e6,2),
        'hc_moe_mean_us_per_layer': moe_us,
        'implied_effective_bw_gb_s_rank': round((routed_bytes_rank+shared_split_rank)/(moe_us*1e-6)/1e9,1),
        'lm_head_bytes_per_rank_mb_assumed_tp2_split': round((248320*h*2/2)/1e6,2),
        'lm_head_observed_us': 408.0,
        'lm_head_implied_bw_gb_s_rank': round((248320*h*2/2)/(408.0*1e-6)/1e9,1),
        'moe_if_same_bw_as_head_ms_40layers': round(40*(routed_bytes_rank+shared_split_rank)/((248320*h*2/2)/408e-6)*1000,3),
        'potential_save_ms_at_head_bw': round(target_moe_ms - 40*(routed_bytes_rank+shared_split_rank)/((248320*h*2/2)/408e-6)*1000,3),
    }
    # step/target budget
    outs = summary['ledger_tp0']['median']
    summary['budget_200tps'] = {
        'current_tps_median':111.577,
        'current_step_gpu_ms':outs['step_gpu_ms'],
        'current_host_wall_ms_tp0':round(summary['ledger_tp0']['wall_ms_median'],3),
        'required_step_ms_at_E2.125':round(2.125/200*1000,3),
        'required_step_ms_at_E2.429':round(2.429/200*1000,3),
        'required_step_ms_at_E3.0':round(3.0/200*1000,3),
        'gpu_cut_needed_ms_at_E2.125':round(outs['step_gpu_ms']-2.125/200*1000,3),
        'host_cut_needed_ms_at_E2.125':round(summary['ledger_tp0']['wall_ms_median']-2.125/200*1000,3),
    }
    json.dump(summary, open(os.path.join(DIR,'l15_profiling_summary.json'),'w'), indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

if __name__ == '__main__':
    main()
