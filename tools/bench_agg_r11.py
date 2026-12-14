#!/usr/bin/env python
"""R11 aggregate-throughput bench: M concurrent streams, decode-only tps per stream
plus steady aggregate = M / median_tpot, and wall-clock aggregate.

Usage: python bench_agg_r11.py --m 2 --n 256 --rounds 2 --out /root/private_data/q4tmp/agg_s2.json
"""
from __future__ import annotations
import argparse, json, statistics, sys, threading, time
sys.path.insert(0, "/root/private_data/q4main/tools")
from verify_decode_tp2 import run

PROMPTS = [
    "The first ten prime numbers are",
    "The history of artificial intelligence began",
    "中国的首都是",
    "Explain how a bicycle gear works in simple terms:",
]

def one_round(m, n, prompts):
    rows, errs = [None] * m, []
    barrier = threading.Barrier(m)
    def worker(i):
        try:
            barrier.wait(timeout=30)
            rows[i] = run(prompts[i], n)
        except Exception as e:  # noqa
            errs.append(f"{i}:{type(e).__name__}:{e}")
    t0 = time.perf_counter()
    ths = [threading.Thread(target=worker, args=(i,)) for i in range(m)]
    for t in ths: t.start()
    for t in ths: t.join()
    wall = time.perf_counter() - t0
    ok = [r for r in rows if r]
    if errs or len(ok) != m:
        return dict(error=errs, done=len(ok))
    tpots = [r["tpot_ms"] for r in ok]
    return dict(
        tpot_ms=[round(x, 3) for x in tpots],
        tps=[r["tps"] for r in ok],
        ttft_ms=[r["ttft_ms"] for r in ok],
        agg_steady=round(m / (statistics.median(tpots) / 1000.0), 3),
        agg_wall=round(m * n / wall, 3),
        wall_s=round(wall, 3),
        sha=[r["sha"] for r in ok],
        tokens=[r["tokens"] for r in ok],
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=2)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    run("The capital of France is", 8)  # warmup
    out = dict(m=a.m, n=a.n, rounds=[])
    for r in range(a.rounds):
        res = one_round(a.m, a.n, PROMPTS)
        res["round"] = r + 1
        out["rounds"].append(res)
        print(json.dumps({k: v for k, v in res.items() if k != "tokens"}, ensure_ascii=False), flush=True)

    good = [r for r in out["rounds"] if "agg_steady" in r]
    if good:
        out["median_agg_steady"] = round(statistics.median(r["agg_steady"] for r in good), 3)
        out["median_agg_wall"] = round(statistics.median(r["agg_wall"] for r in good), 3)
        out["median_tpot"] = round(statistics.median(
            statistics.median(r["tpot_ms"]) for r in good), 3)
        # parity: every round must produce identical token ids per prompt slot
        shas = {tuple(r["sha"]) for r in good}
        out["sha_sets_stable"] = len(shas) == 1
        out["sha_sets"] = [list(s) for s in shas]
        print(json.dumps({k: out[k] for k in
                          ("m", "median_agg_steady", "median_agg_wall", "median_tpot", "sha_sets_stable")},
                         ensure_ascii=False))
    with open(a.out, "w") as f:
        json.dump(out, f)

if __name__ == "__main__":
    main()