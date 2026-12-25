"""HC Gate 1: operator consistency vs exact production chain.

Production reference:
  _hc_combine_norm (Triton) -> F.linear down (hipBLAS) -> hc_silu (Triton)
  -> q4_hc_up_gate_mix_strided (production fast kernel)
Mono reference: q4_split_hc_launch (libq4layersplit.so).

Run with the production venv python on the real machine, fixed checkpoint.
Saves a deterministic, replayable baseline JSON (outputs hashes + mismatch map).
"""
import argparse, ctypes, hashlib, json, os, sys, time
sys.path.insert(0, '/workspace/q4mono')
import torch
import torch.nn.functional as F
import mono_engine as me
from real_weights import Checkpoint, pack_hc
from vllm.models.qwen4_exp.amd.ops import hc as phc

FAST_SO = ('/public/home/libaibai2/q4-release-dist/q4-release/q4home/qwen4_vllm/'
           'venv310/lib/python3.10/site-packages/vllm/models/qwen4_exp/amd/lib/libq4hcgm_fast.so')
SPLIT_SO = '/workspace/build/libq4layersplit.so'
HID, HC, HD, LORA, NDOWN = 8192, 4, 2048, 256, 272


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def sha256_tensor(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def bf16_ulp_at(v):
    # spacing of bf16 around |v|
    a = abs(float(v))
    if a == 0.0:
        return 2.0 ** -133
    import math
    e = math.floor(math.log2(a))
    return 2.0 ** (e - 7)


def compare(name, a, b):
    d = (a.float() - b.float()).abs()
    nz = (d != 0)
    n = int(nz.sum().item())
    idx = torch.nonzero(nz.flatten()).flatten()[:4].tolist() if n else []
    samples = []
    for k in idx:
        av, bv = a.flatten()[k].item(), b.flatten()[k].item()
        samples.append({'idx': k, 'mono': av, 'prod': bv,
                        'abs': abs(float(av) - float(bv)),
                        'ulps': abs(float(av) - float(bv)) / bf16_ulp_at(bv)})
    return {'name': name, 'numel': int(a.numel()), 'nz': n,
            'max_abs': float(d.max().item()) if n else 0.0,
            'max_ulp': max([s['ulps'] for s in samples], default=0.0),
            'samples': samples,
            'sha256_mono': sha256_tensor(a), 'sha256_prod': sha256_tensor(b)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='/workspace/migrated/model_qwen4_exp')
    ap.add_argument('--layer', type=int, default=0)
    ap.add_argument('--trials-per-m', type=int, default=12)
    ap.add_argument('--out', default='/workspace/q4mono/hc_gate1_baseline.json')
    ap.add_argument('--tag', default='baseline')
    args = ap.parse_args()
    dev = torch.device('cuda:0')
    cp = Checkpoint(args.model)
    hw = pack_hc(cp, f'model.language_model.layers.{args.layer}.mlp_hyper_connection', dev)
    lib = ctypes.CDLL(FAST_SO)
    fn = lib.q4_hc_up_gate_mix_strided
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                   ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                   ctypes.c_int, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    ws = me.HCWorkspace(dev, 4)
    report = {
        'tag': args.tag, 'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'model': args.model, 'layer': args.layer,
        'split_so_sha256': sha256_file(SPLIT_SO),
        'prod_fast_so_sha256': sha256_file(FAST_SO),
        'cases': [], 'summary': {},
    }
    stages = ['ro', 'xn', 'lora', 'inj', 'bi']
    mism = {s: 0 for s in stages}
    worst_ulp = {s: 0.0 for s in stages}
    strict = True
    for M in (1, 2, 3, 4):
        for t in range(args.trials_per_m):
            seed = 100 + M * 1000 + t
            torch.manual_seed(seed)
            hidden = torch.randn(M, HID, device=dev, dtype=torch.bfloat16)
            prev = torch.randn(M, HD, device=dev, dtype=torch.bfloat16)
            inj = torch.randn(M, HC, device=dev, dtype=torch.bfloat16)
            ro_ref, xn_ref = phc._hc_combine_norm(hidden, prev, inj, hw.norm, 1e-6, 4)
            down_ref = F.linear(xn_ref, hw.w_down)
            lora_ref = phc.hc_silu(down_ref[:, :LORA], 4)
            inj_ref = down_ref[:, LORA:LORA + HC]
            merged = torch.zeros(M, NDOWN, device=dev, dtype=torch.bfloat16)
            merged[:, :LORA] = lora_ref
            merged[:, LORA:LORA + HC] = inj_ref
            lv = merged[:, :LORA]
            bi_ref = torch.empty(M, HD, device=dev, dtype=torch.bfloat16)
            rc = fn(ctypes.c_void_p(lv.data_ptr()), lv.stride(0), ctypes.c_void_p(hw.w_up.data_ptr()),
                    ctypes.c_void_p(xn_ref.data_ptr()), ctypes.c_void_p(bi_ref.data_ptr()),
                    M, LORA, HC, HD, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
            assert rc == 0
            p = me.HP(); me._fill_hp(p, hidden, prev, inj, hw, ws); p.M = M
            rc = me.load_libs()['split'].q4_split_hc_launch(ctypes.byref(p), me.stream_ptr()); assert rc == 0
            torch.cuda.synchronize()
            outs = {
                'ro': compare('ro', ws.ro[:M], ro_ref),
                'xn': compare('xn', ws.xn[:M], xn_ref),
                'lora': compare('lora', ws.lora[:M], lora_ref),
                'inj': compare('inj', ws.inj[:M], inj_ref),
                'bi': compare('bi', ws.bi[:M], bi_ref),
            }
            row = {'M': M, 'trial': t, 'seed': seed, 'stages': outs}
            report['cases'].append(row)
            for s in stages:
                if outs[s]['nz']:
                    mism[s] += outs[s]['nz']
                    worst_ulp[s] = max(worst_ulp[s], outs[s]['max_ulp'])
                    if s in ('ro', 'xn', 'inj'):
                        strict = False
            if M == 4 and t < 2:
                print(json.dumps({s: {k: outs[s][k] for k in ('nz','max_abs','max_ulp')} for s in stages}), flush=True)
    total_cases = len(report['cases'])
    exact_cases = sum(1 for c in report['cases'] if all(c['stages'][s]['nz'] == 0 for s in stages))
    report['summary'] = {
        'cases': total_cases, 'exact_cases': exact_cases,
        'mismatch_elements_by_stage': mism,
        'worst_ulp_by_stage': worst_ulp,
        'gate1_status': 'PASS_STRICT' if exact_cases == total_cases else ('PASS_WITH_WAIVER' if strict else 'FAIL'),
    }
    print('SUMMARY', json.dumps(report['summary']), flush=True)
    with open(args.out, 'w') as f:
        json.dump(report, f, indent=1)
    print('WROTE', args.out, flush=True)


if __name__ == '__main__':
    main()
