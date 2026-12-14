#!/usr/bin/env python
"""R12 分叉定位探针：同一 prompt 串行参考 vs 多路并发，逐 token 找首个差异位置。

用法：
  python probe_divergence_r11.py --n 256 --m 3 --prompt-idx 0 [--out x.json]

输出每路：first_diff index、该位置 (ref_tok, conc_tok)、差异总数、TPOT。
目的：判定"是否仍在第 86 token 分叉"，而不是只知道指纹不同。
"""
from __future__ import annotations
import argparse, json, statistics, sys, threading
sys.path.insert(0, "/root/private_data/q4main/tools")
from verify_decode_tp2 import run

PROMPTS = [
    "The first ten prime numbers are",
    "The history of artificial intelligence began",
    "中国的首都是",
    "Explain how a bicycle gear works in simple terms:",
]


def diff_positions(a, b):
    n = min(len(a), len(b))
    d = [i for i in range(n) if a[i] != b[i]]
    first = d[0] if d else None
    pair = (a[first], b[first]) if first is not None else None
    return first, pair, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--prompt-idx", type=int, default=0)
    ap.add_argument("--ref-rounds", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    prompt = PROMPTS[a.prompt_idx]
    run("The capital of France is", 8)  # warmup

    refs = [run(prompt, a.n) for _ in range(a.ref_rounds)]
    ref = refs[0]["tokens"]
    ref_self = [len(diff_positions(ref, r["tokens"])[2]) for r in refs[1:]]
    print(json.dumps({"type": "ref", "prompt_idx": a.prompt_idx,
                      "tpot_ms": [r["tpot_ms"] for r in refs],
                      "self_diff_counts": ref_self,
                      "sha": [r["sha"][:8] for r in refs],
                      "n_tokens": len(ref)}, ensure_ascii=False), flush=True)

    rows, errs = [None] * a.m, []
    barrier = threading.Barrier(a.m)

    def worker(i):
        try:
            barrier.wait(timeout=30)
            rows[i] = run(prompt, a.n)
        except Exception as e:  # noqa
            errs.append(f"{i}:{type(e).__name__}:{e}")

    ths = [threading.Thread(target=worker, args=(i,)) for i in range(a.m)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    if errs:
        print(json.dumps({"type": "error", "errs": errs}, ensure_ascii=False))
        return

    out = {"type": "concurrent", "m": a.m, "prompt_idx": a.prompt_idx, "slots": []}
    for i, r in enumerate(rows):
        first, pair, d = diff_positions(ref, r["tokens"])
        out["slots"].append({
            "slot": i, "first_diff": first, "pair": pair,
            "n_diff": len(d), "diff_head": d[:12],
            "tpot_ms": r["tpot_ms"], "sha": r["sha"][:8],
            "exact": first is None,
        })
    out["agg_steady"] = round(a.m / (statistics.median(s["tpot_ms"] for s in out["slots"]) / 1000.0), 3)
    out["all_exact"] = all(s["exact"] for s in out["slots"])
    print(json.dumps({k: v for k, v in out.items() if k != "slots"}, ensure_ascii=False), flush=True)
    for s in out["slots"]:
        print(json.dumps(s, ensure_ascii=False), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f)


if __name__ == "__main__":
    main()