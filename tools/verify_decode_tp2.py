"""Opt-in TP2 acceptance on the local 8101 endpoint. Run on an idle server."""
import hashlib
import json
import math
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

def run(prompt, n):
    payload = dict(model="qwen4", prompt=prompt, temperature=0, seed=123,
                   max_tokens=n, ignore_eos=True, stream=True, return_token_ids=True)
    req = urllib.request.Request("http://127.0.0.1:8101/v1/completions",
        data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"})
    ids, ts, parts = [], [], []
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=150) as response:
        for raw in response:
            if not raw.startswith(b"data: ") or b"[DONE]" in raw:
                continue
            obj = json.loads(raw[6:])
            if "error" in obj:
                raise ValueError(obj["error"])
            if not obj["choices"]:
                continue
            item = obj["choices"][0]
            tok = item.get("token_ids") or []
            parts.append(item["text"])
            if tok:
                ids.extend(tok)
                ts.append(time.perf_counter())
    assert len(ids)==n and len(ts)>1, (len(ids), len(ts), ''.join(parts)[:100])
    if any(i < 0 or i >= 248320 for i in ids):
        raise ValueError("Invalid Qwen4 token, discard throughput")
    dt=(ts[-1]-ts[0])/(n-1)
    row=dict(n=n,events=len(ts),tokens=ids,ttft_ms=round(1000*(ts[0]-start),2),
             tpot_ms=round(1000*dt,3),tps=round(1/dt,3),
             sha=hashlib.sha256(str(ids).encode()).hexdigest(),text=''.join(parts)[:100])
    print(json.dumps(row,ensure_ascii=False),flush=True)
    return row

def generate(p):
    data = dict(prompt=p, model='qwen4', temperature=0, max_tokens=16,
                return_token_ids=True, logprobs=1, seed=123)
    request=urllib.request.Request('http://127.0.0.1:8101/v1/completions',
        data=json.dumps(data).encode(), headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request, timeout=120) as response:
        choice=json.load(response)['choices'][0]
    ids=choice['token_ids']
    lp=choice['logprobs']['token_logprobs']
    valid=bool(ids) and all(0<=i<248320 for i in ids) and len(lp)==len(ids) and all(
        v is not None and math.isfinite(v) and v<=0.001 for v in lp)
    return dict(tokens=ids,text=choice['text'],valid=valid)

if __name__=="__main__":
    samples=["The capital of France is","The first ten prime numbers are",
             "The history of artificial intelligence began", "中国的首都是"]
    run(samples[0],8)
    results=[run(p,48) for p in samples[1:]+[samples[1],samples[2]]]
    assert all(results[i]["tokens"]==results[i+3]["tokens"] for i in (0,1))
    print(json.dumps(dict(median=statistics.median(r["tps"] for r in results),
        same=[results[i]["sha"]==results[i+3]["sha"] for i in (0,1)])),flush=True)
    prompts=['1+1=', 'The first ten prime numbers are','中国的首都是']
    ref=[generate(p) for p in prompts]
    print(json.dumps(ref,ensure_ascii=False),flush=True)
    assert all(r['valid'] for r in ref)
    with ThreadPoolExecutor(3) as pool:
        concurrent=list(pool.map(generate,prompts))
    repeat=[generate(p) for p in prompts]
    print(json.dumps(dict(concurrent=concurrent,repeat=repeat),ensure_ascii=False))
    print(json.dumps(dict(all_valid=all(r['valid'] for r in concurrent+repeat),
        same_after_reuse=[x==y for x,y in zip(ref,repeat)],
        same_batched=[x==y for x,y in zip(ref,concurrent)])))

    assert all(r["valid"] for r in concurrent+repeat) and ref == repeat
