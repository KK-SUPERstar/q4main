"""Cross-request state isolation gate for a running OpenAI server.

Sends A -> B -> A (and optionally A->B->A->C->A), comparing exact token IDs and
logprobs of the repeated A request; also checks the A output hash against an
optional frozen reference JSON.
"""
import argparse, hashlib, json, sys, time, urllib.request


def call(base, prompt, max_tokens, temperature=0.0, timeout=600):
    body = {
        'model': 'qwen4',
        'messages': [{'role': 'user', 'content': prompt}],
        'max_tokens': max_tokens,
        'temperature': temperature,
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
    lp = (ch.get('logprobs') or {}).get('content') or []
    tokens = [x.get('token') for x in lp]
    logprobs = [x.get('logprob') for x in lp]
    content = ch['message']['content']
    return {
        'content': content,
        'content_sha256': hashlib.sha256(content.encode()).hexdigest(),
        'tokens': tokens,
        'token_sha256': hashlib.sha256(json.dumps(tokens, ensure_ascii=False).encode()).hexdigest(),
        'logprobs': logprobs,
        'wall_sec': round(dt, 4),
    }


def compare_long(a, b):
    out = {
        'token_eq': a['tokens'] == b['tokens'],
        'content_eq': a['content_sha256'] == b['content_sha256'],
        'n_tokens_a': len(a['tokens']),
        'n_tokens_b': len(b['tokens']),
    }
    x, y = a['logprobs'], b['logprobs']
    if len(x) == len(y):
        out['logprob_max_abs_diff'] = max((abs(p - q) for p, q in zip(x, y)), default=0.0)
        out['logprobs_exact'] = x == y
    else:
        out['logprob_max_abs_diff'] = None
        out['logprobs_exact'] = False
    first = next((i for i, (p, q) in enumerate(zip(a['tokens'], b['tokens'])) if p != q), None)
    if first is None and len(a['tokens']) != len(b['tokens']):
        first = min(len(a['tokens']), len(b['tokens']))
    out['first_diff_token_idx'] = first
    out['ok'] = bool(out['token_eq'] and out['content_eq'] and out['logprobs_exact'])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='http://127.0.0.1:8118')
    ap.add_argument('--out')
    ap.add_argument('--reference', help='tokens_base json whose short_greeting is used for external hash check')
    args = ap.parse_args()

    A_prompt = 'Hello! Reply with one short greeting.'
    B_prompt = 'Explain in detail how a transformer decoder layer works, including attention, RMSNorm, MoE and residual connections.'
    C_prompt = 'Count from 1 to 100 in words.'
    seq = [('A1', A_prompt, 24), ('B1', B_prompt, 64), ('A2', A_prompt, 24),
           ('C1', C_prompt, 32), ('A3', A_prompt, 24)]
    got = {}
    for name, prompt, n in seq:
        got[name] = call(args.base, prompt, n)
        print(name, 'tokens=', len(got[name]['tokens']), 'sha=', got[name]['content_sha256'][:16],
              'wall=', got[name]['wall_sec'], flush=True)

    checks = {
        'A1_vs_A2': compare_long(got['A1'], got['A2']),
        'A1_vs_A3': compare_long(got['A1'], got['A3']),
        'A2_vs_A3': compare_long(got['A2'], got['A3']),
    }
    if args.reference:
        ref = json.load(open(args.reference))
        cases = {c['name']: c for c in ref.get('cases', [])}
        if 'short_greeting' in cases:
            ref_a = cases['short_greeting']
            ref_sha = ref_a.get('content_sha256')
            checks['A_vs_reference'] = {
                'ok': got['A1']['content_sha256'] == ref_sha,
                'got_sha': got['A1']['content_sha256'],
                'ref_sha': ref_sha,
                'token_eq': got['A1']['tokens'] == ref_a.get('tokens'),
            }
            if got['A1']['tokens'] == ref_a.get('tokens') and len(ref_a.get('logprobs', [])) == len(got['A1']['logprobs']):
                checks['A_vs_reference']['logprobs_exact'] = got['A1']['logprobs'] == ref_a['logprobs']
                checks['A_vs_reference']['logprob_max_abs_diff'] = max(
                    (abs(p - q) for p, q in zip(ref_a['logprobs'], got['A1']['logprobs'])), default=0.0)
    all_ok = all(v.get('ok', False) for v in checks.values() if 'ok' in v)
    result = {'ok': bool(all_ok), 'checks': checks,
              'outputs': {k: {kk: vv for kk, vv in v.items() if kk not in ('tokens', 'logprobs')}
                          for k, v in got.items()}}
    print(json.dumps(result, ensure_ascii=False, indent=1))
    if args.out:
        json.dump(result, open(args.out, 'w'), ensure_ascii=False, indent=1)
        print('WROTE', args.out)
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()