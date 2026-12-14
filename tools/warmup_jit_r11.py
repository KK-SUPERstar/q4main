#!/usr/bin/env python
"""R13 JIT 预热脚本：在服务对外前把所有 prefill/decode 路径形状跑一遍，
避免推理期 Triton JIT 造成 TTFT 数十秒尖峰。

覆盖：
  1. 4 个基准 prompt，单流 8 tokens（decode 图 + 基本 prefill）
  2. 同 4 prompt，M=2/3/4 并发（并发 prefill + 批形状）
  3. 长上下文 prompt（--long-tokens，默认 2048），单流 + M=2（chunked prefill 路径）

判据：跑完后服务日志不应再出现新的 "Triton kernel JIT compilation during inference"。
用法：python tools/warmup_jit_r11.py [--long-tokens 2048] [--url http://127.0.0.1:8101/v1/completions]
"""
from __future__ import annotations
import argparse, json, sys, threading, time, urllib.request

URL = "http://127.0.0.1:8101/v1/completions"
TARGET_URL = URL

PROMPTS = [
    "The first ten prime numbers are",
    "The history of artificial intelligence began",
    "中国的首都是",
    "Explain how a bicycle gear works in simple terms:",
]

LONG_TEXT = (
    "The transformer architecture processes sequences in parallel. "
    "Attention heads project queries, keys and values into subspaces. "
    "A rotary position embedding rotates pairs of dimensions by angle. "
)


def run(prompt, n, tag):
    payload = dict(model="qwen4", prompt=prompt, temperature=0, seed=123,
                   max_tokens=n, ignore_eos=True, stream=True)
    req = urllib.request.Request(TARGET_URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = None
    with urllib.request.urlopen(req, timeout=400) as r:
        for raw in r:
            if first is None and raw.startswith(b"data: "):
                first = time.perf_counter()
    ttft = round(1000 * (first - t0), 1) if first else -1
    print(f"{tag}: ttft_ms={ttft}", flush=True)
    return ttft


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long-tokens", type=int, default=2048)
    ap.add_argument("--url", default=URL)
    ap.add_argument("--fail-ms", type=float, default=8000.0,
                    help="单请求 TTFT 超过该值记 fail（JIT 尖峰阈值）")
    a = ap.parse_args()
    global TARGET_URL
    TARGET_URL = a.url

    fails, worst = 0, 0.0
    def rec(tt):
        nonlocal fails, worst
        worst = max(worst, tt)
        if tt > a.fail_ms or tt < 0:
            nonlocal fails
            fails += 1

    for i, p in enumerate(PROMPTS):
        rec(run(p, 8, f"single_p{i}"))

    for m in (2, 3, 4):
        bar = threading.Barrier(m)
        ths = [threading.Thread(target=lambda i=i: (bar.wait(timeout=30),
               rec(run(PROMPTS[i], 8, f"m{m}_p{i}")))) for i in range(m)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()

    long_prompt = LONG_TEXT * (a.long_tokens // len(LONG_TEXT.split()) + 1)
    long_prompt = " ".join(long_prompt.split()[:a.long_tokens])
    rec(run(long_prompt, 8, f"long_{a.long_tokens}"))
    for i in range(2):
        bar = threading.Barrier(2)
        ths = [threading.Thread(target=lambda: (bar.wait(timeout=30),
               rec(run(long_prompt, 8, f"long_m2_{i}")))) for _ in range(2)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()

    print(json.dumps({"result": "FAIL" if fails else "PASS",
                      "fails": fails, "worst_ttft_ms": worst,
                      "threshold_ms": a.fail_ms}))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()