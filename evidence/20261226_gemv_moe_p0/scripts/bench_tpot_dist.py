#!/usr/bin/env python
"""Per-prompt TPOT distribution bench for gfx936 TP2 acceptance.

Extends bench_decode_ab methodology: same SSE token-id stream, but keeps event
timestamps + cumulative token counts and reports P50/P95 of amortized
per-output-token intervals (MTP multi-token events divide gap by new tokens).
Single concurrency, fixed greedy seed. n=256.
"""
from __future__ import annotations
import argparse, hashlib, json, statistics, sys, time, urllib.request

from bisect import bisect_left
import os

URL = "http://127.0.0.1:%d/v1/completions" % int(os.getenv("Q4_PORT", "8101"))
PROMPTS = [
    "The first ten prime numbers are",
    "The history of artificial intelligence began",
    "中国的首都是",
]

def pct(xs, q):
    if not xs: return None
    xs = sorted(xs)
    i = min(len(xs)-1, max(0, int(round(q*(len(xs)-1)))))
    return xs[i]

def run(prompt, n):
    payload = dict(model="qwen4", prompt=prompt, temperature=0, seed=123,
                   max_tokens=n, ignore_eos=True, stream=True, return_token_ids=True)
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    ids, ts, cum, parts = [], [], [], []
    t0 = time.perf_counter()
    done = False
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            if not raw.startswith(b"data:"):
                continue
            data = raw[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            obj = json.loads(data)
            if obj.get("error"):
                raise ValueError(obj["error"])
            ch = obj.get("choices") or []
            if not ch:
                continue
            item = ch[0]
            toks = item.get("token_ids") or []
            if item.get("text"):
                parts.append(item["text"])
            if toks:
                ids.extend(toks)
                ts.append(time.perf_counter())
                cum.append(len(ids))
    end = time.perf_counter()
    if not done or len(ids) != n or len(ts) < 2:
        raise ValueError((done, len(ids), len(ts)))
    return measure(ids, ts, cum, parts, t0, end)


def measure(ids, ts, cum, parts, t0, end):
    n = len(ids)
    for i, token in enumerate(ids):
        if type(token) is not int or not 0 <= token < 248320:
            raise ValueError(f"invalid Qwen4 token at index {i}; throughput discarded")
    if (len(ts) != len(cum) or len(ts) < 2 or cum[-1] != n or cum[0] < 1
            or ts[0] < t0 or end < ts[-1] or ts[-1] <= ts[0]
            or any(b <= a for a, b in zip(cum, cum[1:]))
            or any(b < a for a, b in zip(ts, ts[1:]))):
        raise ValueError("invalid SSE timeline")
    decode_n = n - cum[0]
    # At each token endpoint, time delivery of the preceding 128 final tokens.
    # Tokens coalesced in one event share its arrival timestamp.
    windows = [ts[bisect_left(cum, i)] - ts[bisect_left(cum, i - 128)]
               for i in range(cum[0] + 128, n + 1)]
    slowest = max(windows, default=0.0)
    e2e = end - t0
    # decode intervals after first token; amortize each event gap over new tokens
    per_tok_ms, event_gap_ms, new_counts = [], [], []
    for i in range(1, len(ts)):
        gap_ms = 1000*(ts[i]-ts[i-1])
        k = max(1, cum[i]-cum[i-1])
        event_gap_ms.append(gap_ms)
        new_counts.append(k)
        per_tok_ms.extend([gap_ms/k]*k)
    wall_ms = 1000*(ts[-1]-ts[0])
    return {
        "n": n, "events": len(ts), "tokens": ids,
        "ttft_ms": round(1000*(ts[0]-t0), 2),
        "decode_wall_ms": round(wall_ms, 2),
        "events_ms": [round((v-t0)*1000, 4) for v in ts],
        "cumulative_tokens": cum,
        "e2e_ms": round(e2e * 1000, 3),
        "e2e_tps": round(n / e2e, 3),
        "last_token_tps": round(n / (ts[-1]-t0), 3),
        "min_window128_tps": round(128 / slowest, 3) if slowest else None,
        "performance_pass": bool(slowest and slowest < 1.28 and
                                 e2e < n * 0.010 and wall_ms < decode_n * 10),
        "tps": round(decode_n/(wall_ms/1000), 3),
        "tpot_mean_ms": round(wall_ms/decode_n, 3),
        "pertok_p50_ms": round(pct(per_tok_ms, .50), 3),
        "pertok_p95_ms": round(pct(per_tok_ms, .95), 3),
        "pertok_max_ms": round(max(per_tok_ms), 3),
        "event_gap_p50_ms": round(pct(event_gap_ms, .50), 3),
        "event_gap_p95_ms": round(pct(event_gap_ms, .95), 3),
        "tokens_per_event_mean": round(decode_n/max(1,len(ts)-1), 3),
        "sha": hashlib.sha256(str(ids).encode()).hexdigest(),
        "text": "".join(parts)[:80],
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--reference", help="same prompts and length, baseline JSON")
    ap.add_argument("--prompts", help="UTF-8 JSON list of prompt strings")
    ap.add_argument("--skip-warmup", action="store_true")
    a = ap.parse_args()
    if a.strict and not a.reference:
        ap.error("--strict requires --reference")
    prompts = PROMPTS
    if a.prompts:
        with open(a.prompts, encoding="utf-8") as source:
            prompts = json.load(source)
        if not isinstance(prompts, list) or not prompts or not all(isinstance(p, str) and p for p in prompts):
            ap.error("expected nonempty prompt list")
    if not a.skip_warmup:
        run("The capital of France is", 8)
    rows = [run(p, a.n) for p in prompts]
    rows.append(run(prompts[0], a.n))
    reference_exact = None
    first_differences = None
    if a.reference:
        with open(a.reference, encoding="utf-8") as source:
            expected = json.load(source)["tokens"]
        actual = [r["tokens"] for r in rows]
        reference_exact = expected == actual
        first_differences = []
        for i, (old, new) in enumerate(zip(expected, actual)):
            delta = next((j for j, (x, y) in enumerate(zip(old, new), 1) if x != y), None)
            if delta is None and len(old) != len(new):
                delta = min(len(old), len(new)) + 1
            first_differences.append(delta)
        if len(expected) != len(actual):
            raise ValueError("reference prompt count does not match")
    summary = {
        "reference_exact": reference_exact,
        "first_difference_1based": first_differences,
        "min_e2e_tps": min(r["e2e_tps"] for r in rows),
        "performance_pass": all(r["performance_pass"] for r in rows),
        "tag": a.tag, "n": a.n,
        "tps_median": round(statistics.median(r["tps"] for r in rows[:-1]), 3),
        "tpot_mean_median": round(statistics.median(r["tpot_mean_ms"] for r in rows[:-1]), 3),
        "pertok_p50_worst": max(r["pertok_p50_ms"] for r in rows[:-1]),
        "pertok_p95_worst": max(r["pertok_p95_ms"] for r in rows[:-1]),
        "repeat_exact": rows[0]["tokens"] == rows[-1]["tokens"],
    }
    out = dict(summary=summary, rows=[{k:v for k,v in r.items() if k!="tokens"} for r in rows],
               tokens=[r["tokens"] for r in rows])
    with open(a.out, "w") as f:
        json.dump(out, f)
    print(json.dumps(summary, ensure_ascii=False))
    for i,r in enumerate(rows):
        print(i, {k:r[k] for k in ("tps","tpot_mean_ms","pertok_p50_ms","pertok_p95_ms","pertok_max_ms","tokens_per_event_mean")})

    if a.strict and not (reference_exact and summary["performance_pass"] and summary["repeat_exact"]):
        raise SystemExit(1)

if __name__ == "__main__":
    main()
