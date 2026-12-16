#!/usr/bin/env python
"""R09 G4 end-to-end decode throughput A/B bench (uses project run() methodology).

Measures single-user decode tps (SSE token-id timestamps, TPOT=(t_last-t_first)/(n-1)),
records token hashes for cross-run bitwise parity. Run on idle 8101 server.

Usage: python bench_decode_ab.py --tag fused --out /root/private_data/q4tmp/ab_fused.json
"""
from __future__ import annotations
import argparse, json, statistics, sys
sys.path.insert(0, "/root/private_data/q4main/tools")
from verify_decode_tp2 import run

PROMPTS = [
    "The first ten prime numbers are",
    "The history of artificial intelligence began",
    "中国的首都是",
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=256)
    args = ap.parse_args()
    run("The capital of France is", 8)  # warmup / JIT
    rows = [run(p, args.n) for p in PROMPTS]
    rows.append(run(PROMPTS[0], args.n))  # repeat for intra-run parity
    med = statistics.median(r["tps"] for r in rows[:3])
    out = {
        "tag": args.tag, "n": args.n,
        "median_tps": round(med, 3),
        "mean_tps": round(statistics.mean(r["tps"] for r in rows[:3]), 3),
        "rows": [{"tps": r["tps"], "tpot_ms": r["tpot_ms"],
                  "ttft_ms": r["ttft_ms"], "sha": r["sha"]} for r in rows],
        "repeat_exact": rows[0]["tokens"] == rows[3]["tokens"],
        "tokens": [r["tokens"] for r in rows],
    }
    with open(args.out, "w") as f:
        json.dump(out, f)
    print(json.dumps({k: out[k] for k in ("tag", "median_tps", "mean_tps", "repeat_exact")},
                     ensure_ascii=False))
    print("rows_tps=", [r["tps"] for r in rows])

if __name__ == "__main__":
    main()