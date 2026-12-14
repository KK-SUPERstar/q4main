"""R11 并发 parity 判定探针。

三个问题一次答清：
  A. 同一 prompt 并发两次，两个返回是否逐位相同？—— 回答「状态是否跨序列串味」
  B. 两个不同 prompt 并发，是否各自等于串行参考？—— 回答「端到端 parity」
  C. 并发时的聚合吞吐是多少？—— 回答「聚合口径能不能过 100」

用法（真机）：
  python probe_parity_r11.py --rounds 6 --max-tokens 32
"""
from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://127.0.0.1:8101/v1/completions"
PROMPTS = [
    "1+1=",
    "The first ten prime numbers are",
    "\u4e2d\u56fd\u7684\u9996\u90fd\u662f",
]


def generate(prompt: str, max_tokens: int, barrier: threading.Barrier | None = None) -> dict:
    payload = dict(
        model="qwen4", prompt=prompt, temperature=0, seed=123,
        max_tokens=max_tokens, ignore_eos=True,
        return_token_ids=True, logprobs=5,
    )
    req = urllib.request.Request(
        URL, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    if barrier is not None:
        try:
            barrier.wait(timeout=30)
        except threading.BrokenBarrierError:
            pass
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        choice = json.load(resp)["choices"][0]
    dt = time.perf_counter() - t0
    ids = choice["token_ids"]
    return {
        "ids": ids,
        "sha": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()[:16],
        "ms": dt * 1000.0,
        "logprobs": choice.get("logprobs"),
        "tps": len(ids) / dt if dt > 0 else 0.0,
    }


def first_diff(a: list[int], b: list[int]):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i + 1, x, y
    if len(a) != len(b):
        return min(len(a), len(b)) + 1, None, None
    return None


def run_group(idx_list: list[int], max_tokens: int, concurrent: bool) -> list[dict]:
    if not concurrent:
        return [generate(PROMPTS[i], max_tokens) for i in idx_list]
    barrier = threading.Barrier(len(idx_list))
    with ThreadPoolExecutor(max_workers=len(idx_list)) as ex:
        futs = [ex.submit(generate, PROMPTS[i], max_tokens, barrier) for i in idx_list]
        return [f.result() for f in futs]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=32)
    args = ap.parse_args()

    # 1) 串行参考：每个 prompt 跑两遍，必须自洽，否则没有判据
    refs = []
    for p in PROMPTS:
        a = generate(p, args.max_tokens)
        b = generate(p, args.max_tokens)
        d = first_diff(a["ids"], b["ids"])
        if d is not None:
            print(json.dumps({"fatal": "serial_unstable", "prompt": p, "diff": d}), flush=True)
            return 2
        refs.append(a)
    print(json.dumps({
        "type": "serial_refs",
        "sha": [r["sha"] for r in refs],
        "tps": [round(r["tps"], 2) for r in refs],
        "ms": [round(r["ms"], 1) for r in refs],
    }), flush=True)

    summary: dict[str, dict] = {}

    # 2) A：同一 prompt 并发两次 —— 状态隔离的判定性测试
    same_bad = 0
    same_rows = []
    for rnd in range(1, args.rounds + 1):
        out = run_group([0, 0], args.max_tokens, concurrent=True)
        a, b = out[0], out[1]
        pair_diff = first_diff(a["ids"], b["ids"])
        vs_ref = [first_diff(refs[0]["ids"], a["ids"]), first_diff(refs[0]["ids"], b["ids"])]
        if pair_diff is not None or any(x is not None for x in vs_ref):
            same_bad += 1
        row = {
            "round": rnd,
            "sha_a": a["sha"], "sha_b": b["sha"],
            "pair_diff": pair_diff, "vs_ref": vs_ref,
            "agg_tps": round(a["tps"] + b["tps"], 2),
        }
        same_rows.append(row)
        print(json.dumps({"cell": "A_same_prompt_x2", **row}), flush=True)
    summary["A_same_prompt_x2"] = {
        "rounds": args.rounds,
        "contaminated_rounds": same_bad,
        "agg_tps_median": sorted(r["agg_tps"] for r in same_rows)[len(same_rows) // 2],
    }

    # 3) B：两个不同 prompt 并发 vs 串行参考
    diff_bad = 0
    b_rows = []
    for rnd in range(1, args.rounds + 1):
        out = run_group([0, 1], args.max_tokens, concurrent=True)
        div = [first_diff(refs[i]["ids"], out[j]["ids"]) for j, i in enumerate([0, 1])]
        if any(x is not None for x in div):
            diff_bad += 1
        row = {
            "round": rnd,
            "sha": [o["sha"] for o in out],
            "divergence": div,
            "agg_tps": round(sum(o["tps"] for o in out), 2),
        }
        b_rows.append(row)
        print(json.dumps({"cell": "B_diff_prompts_x2", **row}), flush=True)
    summary["B_diff_prompts_x2"] = {
        "rounds": args.rounds,
        "contaminated_rounds": diff_bad,
        "agg_tps_median": sorted(r["agg_tps"] for r in b_rows)[len(b_rows) // 2],
    }

    serial_agg = sum(r["tps"] for r in refs[:2]) / len(refs[:2])
    print(json.dumps({
        "type": "summary",
        "serial_single_tps_median": round(sorted(r["tps"] for r in refs)[len(refs) // 2], 2),
        "serial_two_stream_agg_tps": round(serial_agg, 2),
        "summary": summary,
    }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())