"""HC Gate 3: token-level fingerprint regression against a running OpenAI server.

Usage:
  python3 hc_token_gate.py --out /workspace/q4mono/tokens_modular.json --tag modular
  python3 hc_token_gate.py --out /workspace/q4mono/tokens_hybrid.json --tag hybrid
  python3 hc_token_gate.py --compare tokens_modular.json tokens_hybrid.json

Captures generated token strings (via logprobs.content), logprobs, content hash,
usage and wall time for short/decode/long-output/long-context/86-token cases.
"""
import argparse, hashlib, json, sys, time, urllib.request

BASE = 'http://127.0.0.1:8117'

def long_context_text():
    para = ("Archive record: the calibration batch Q4-MONO-731 uses purple ledger code 4821 "
            "and records an asymmetric temperature offset of 0.375. ")
    lines = [f"{i:02d}. " + para for i in range(1, 46)]
    lines.append("Question: What is the ledger code for calibration batch Q4-MONO-731? Answer with the code only.")
    return "\n".join(lines)

SUITES = [
    {'name': 'short_greeting', 'max_tokens': 24, 'temperature': 0,
     'prompt': 'Hello! Reply with one short greeting.'},
    {'name': 'count_1_100', 'max_tokens': 128, 'temperature': 0,
     'prompt': 'Count from 1 to 100 in words.'},
    {'name': 'code_step', 'max_tokens': 128, 'temperature': 0,
     'prompt': 'Write a Python function that computes the nth Fibonacci number iteratively. Return only code.'},
    {'name': 'long_output_256', 'max_tokens': 256, 'temperature': 0,
     'prompt': 'Explain in detail how a transformer decoder layer works, including attention, RMSNorm, MoE and residual connections.'},
    {'name': 'token86_regression', 'max_tokens': 128, 'temperature': 0,
     'prompt': 'Write a detailed step-by-step guide for deploying an inference service on Linux. Include commands and checks.'},
    {'name': 'long_context_retrieval', 'max_tokens': 48, 'temperature': 0,
     'prompt': long_context_text()},
]

def request(base, suite, timeout=600):
    body = {
        'model': 'qwen4',
        'messages': [{'role': 'user', 'content': suite['prompt']}],
        'max_tokens': suite['max_tokens'],
        'temperature': suite['temperature'],
        'logprobs': True,
        'top_logprobs': 0,
    }
    req = urllib.request.Request(base + '/v1/chat/completions',
                                 data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode())
    dt = time.time() - t0
    ch = data['choices'][0]
    content = ch['message']['content']
    lp = (ch.get('logprobs') or {}).get('content') or []
    tokens = [x.get('token') for x in lp]
    logprobs = [x.get('logprob') for x in lp]
    usage = data.get('usage') or {}
    return {
        'name': suite['name'],
        'prompt_tokens': usage.get('prompt_tokens'),
        'completion_tokens': usage.get('completion_tokens'),
        'total_tokens': usage.get('total_tokens'),
        'finish_reason': ch.get('finish_reason'),
        'content': content,
        'content_sha256': hashlib.sha256(content.encode()).hexdigest(),
        'tokens': tokens,
        'token_sha256': hashlib.sha256(json.dumps(tokens, ensure_ascii=False).encode()).hexdigest(),
        'logprobs': logprobs,
        'wall_sec': round(dt, 4),
        'tok_per_sec_wall': round((usage.get('completion_tokens') or 0) / dt, 3) if dt > 0 else None,
    }

def compare(a_path, b_path):
    a = json.load(open(a_path)); b = json.load(open(b_path))
    am = {x['name']: x for x in a['cases']}; bm = {x['name']: x for x in b['cases']}
    out = {'ok': True, 'cases': []}
    for name in am:
        x, y = am[name], bm.get(name)
        if y is None:
            out['ok'] = False; out['cases'].append({'name': name, 'status': 'MISSING'}); continue
        ta, tb = x['tokens'], y['tokens']
        first = next((i for i, (p, q) in enumerate(zip(ta, tb)) if p != q), None)
        if first is None and len(ta) != len(tb):
            first = min(len(ta), len(tb))
        token_eq = (ta == tb)
        content_eq = (x['content_sha256'] == y['content_sha256'])
        lpd = 0.0
        if len(x['logprobs']) == len(y['logprobs']):
            lpd = max((abs(p - q) for p, q in zip(x['logprobs'], y['logprobs'])), default=0.0)
        ok = token_eq and content_eq and first is None
        out['ok'] = out['ok'] and ok
        out['cases'].append({
            'name': name, 'ok': ok, 'token_eq': token_eq, 'content_eq': content_eq,
            'n_tokens_a': len(ta), 'n_tokens_b': len(tb), 'first_diff_token_idx': first,
            'first_diff_a': ta[first] if first is not None and first < len(ta) else None,
            'first_diff_b': tb[first] if first is not None and first < len(tb) else None,
            'max_abs_logprob_diff': lpd,
            'wall_a': x['wall_sec'], 'wall_b': y['wall_sec'],
        })
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if out['ok'] else 1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default=BASE)
    ap.add_argument('--out')
    ap.add_argument('--tag', default='run')
    ap.add_argument('--only')
    ap.add_argument('--compare', nargs=2)
    ap.add_argument('--timeout', type=int, default=600)
    args = ap.parse_args()
    if args.compare:
        sys.exit(compare(*args.compare))
    cases = []
    for s in SUITES:
        if args.only and s['name'] != args.only:
            continue
        r = request(args.base, s, timeout=args.timeout)
        print(s['name'], 'tokens=', len(r['tokens']), 'completion=', r['completion_tokens'],
              'wall=', r['wall_sec'], 'sha=', r['content_sha256'][:16], flush=True)
        cases.append(r)
    if args.out:
        json.dump({'tag': args.tag, 'cases': cases}, open(args.out, 'w'), ensure_ascii=False, indent=1)
        print('WROTE', args.out, flush=True)

if __name__ == '__main__':
    main()
