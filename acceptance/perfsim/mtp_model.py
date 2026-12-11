"""MTP 的联合建模：草稿成本、验证成本、接受率、有效输出 token。

以前的预算把 MTP 写成一行固定开销（4 ms × drafts/3），既不影响吞吐也不影响
排序，等于没建模。这里按一步真实的执行结构算：

  一步 = 主干前向(1 次) + 每层草稿前向(d 次) + 一次验证
  输出 = 1 + Σ 接受数

关键是不能拿“接受率”当乘数：接受是逐位置的，第 i 个草稿位置只有在前 i-1 个
都被接受时才有机会贡献 token。所以

  E[tokens] = 1 + a1 + a1*a2 + a1*a2*a3 ...

接受率本身没有实测，全部作为**输入参数**扫，不写死成某个数。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# 一步里的固定成本项（来自 b13_results.json best 的分解）
BASE_MS = 7.9196
LAUNCH_MS = 4.152
WEIGHT_MS = 3.1376
ELEM_MS = 0.30
OTHER_MS = 0.33

# MTP 层每个草稿位置要重跑一次：权重读取按 MTP 层字节/参考带宽估
MTP_WEIGHT_MS = 0.800 * 2**30 / (1059.4e9) * 1000.0   # 0.800 GiB/卡 @1059.4 GB/s
MTP_LAUNCHES = 26                                     # 与 GDN 层同量级的细粒度发射


def expected_tokens(acc):
    t = 1.0
    p = 1.0
    for a in acc:
        p *= a
        t += p
    return t


def step_cost_ms(drafts, launch_us=MTP_LAUNCHES and 4.0):
    if drafts == 0:
        return BASE_MS, 0.0
    extra = drafts * (MTP_WEIGHT_MS + MTP_LAUNCHES * launch_us / 1000.0)
    return BASE_MS + extra, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="acceptance/perfsim/mtp_model.json")
    args = ap.parse_args()

    grid = []
    for drafts in (1, 2, 3):
        for lo, hi in ((0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9)):
            # 后续位置按每档递减 0.1，不假设三个位置同一个接受率
            acc = [max(0.35, lo - 0.1 * i) for i in range(drafts)]
            tokens = expected_tokens(acc)
            cost, extra = step_cost_ms(drafts)
            grid.append({
                "drafts": drafts,
                "acceptance_first": acc[0],
                "acceptance_list": [round(a, 3) for a in acc],
                "expected_tokens_per_step": round(tokens, 4),
                "step_ms": round(cost, 4),
                "mtp_extra_ms": round(extra, 4),
                "ms_per_token": round(cost / tokens, 4),
                "tok_s": round(1000.0 * tokens / cost, 2),
            })

    # 盈亏平衡：MTP 只有在 cost/tokens < base/1 时才值得开
    base_tok_s = 1000.0 / BASE_MS
    best = max(grid, key=lambda r: r["tok_s"])
    out = {
        "schema": "mtp-model-v1",
        "base": {"step_ms": BASE_MS, "tok_s": round(base_tok_s, 2),
                 "breakdown": {"launch": LAUNCH_MS, "weights": WEIGHT_MS,
                               "elem": ELEM_MS, "other": OTHER_MS}},
        "mtp_weight_ms_per_draft": round(MTP_WEIGHT_MS, 4),
        "mtp_launches_per_draft": MTP_LAUNCHES,
        "acceptance_is_input": True,
        "grid": grid,
        "best_by_assumption": best,
        "note": ("接受率没有实测，表中每一行都是一种假设；结论只用于确定"
                 "“需要多高的接受率才值得开 MTP”，不作为性能承诺。"),
    }
    Path(args.out).write_text(json.dumps(out, indent=1))

    print(f"base {BASE_MS} ms = {base_tok_s:.2f} tok/s; "
          f"MTP 每草稿 {MTP_WEIGHT_MS:.3f} ms 权重 + {MTP_LAUNCHES} 次发射")
    print(f"{'drafts':>7}{'a1':>6}{'tokens':>8}{'step ms':>9}{'ms/tok':>8}{'tok/s':>8}")
    for r in grid:
        print(f"{r['drafts']:>7}{r['acceptance_first']:>6.2f}"
              f"{r['expected_tokens_per_step']:>8.3f}{r['step_ms']:>9.3f}"
              f"{r['ms_per_token']:>8.3f}{r['tok_s']:>8.2f}")
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
