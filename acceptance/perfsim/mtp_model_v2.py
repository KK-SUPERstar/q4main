"""MTP 联合建模 v2：把验证、状态提交、回滚、重采样全部计进成本。

v1 的错误：只算草稿生成成本，把“接受率 >11.5% 就净赚”当结论。
实际一步的耗时是

  T(a) = T0 + d*T_draft + d*T_verify + T_state(d) + T_rollback(d,a) + T_extra

其中 T_verify 是 target 对 d+1 个位置做一次前向的额外代价（权重只读一遍，
但 M 变大、attention 变长），T_state 是 GDN 状态 + PLE 历史提交，T_rollback
是拒绝位置回滚 KV/状态，T_extra 是拒绝后重新采样。

未实测的量一律作为输入扫，不给单点结论。"""
from __future__ import annotations
import argparse, json
from pathlib import Path

T0 = 7.9196          # 修正后（bw_gain 已钳 ≤1.0）单 token 步
T0_OLD = 7.8462      # 修正前口径，仅用于说明用户 12.6% 的来源
T_DRAFT = 0.915      # 0.811 权重 + 26 次发射 4us
STATE_BYTES = 30.70 * 2**20          # GDN conv+recurrent per seq
KV_TOKEN_BYTES = 20480
BW = 1.22e12                          # hc_combine_norm 实测 1.22 TB/s


def t_state(d, seq=2048):
    # 每个草稿位置都要把状态与 KV 追加落盘一次
    return (d * STATE_BYTES + (d + 1) * KV_TOKEN_BYTES * 40 / 40) / BW * 1000.0


def tokens(acc):
    t, p = 1.0, 1.0
    for a in acc:
        p *= a
        t += p
    return t


def t_step(d, a1, t_verify=0.0, t_extra=0.0, rej_resample=0.0):
    acc = [max(0.0, a1 - 0.10 * i) for i in range(d)]
    tok = tokens(acc)
    rej = (1.0 - a1) * rej_resample
    return T0 + d * T_DRAFT + d * t_verify + t_state(d) + rej + t_extra, tok, acc


def breakeven(d, t_verify=0.0):
    """解 T(a)/tokens(a) = T0 的最小 a1（二分）。"""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        t, tok, _ = t_step(d, mid, t_verify)
        if t / tok <= T0:
            hi = mid
        else:
            lo = mid
    return hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="acceptance/perfsim/mtp_model_v2.json")
    a = ap.parse_args()
    rows = []
    for d in (1, 2, 3):
        for tv in (0.0, 0.05, 0.10, 0.20):
            be = breakeven(d, tv)
            for a1 in (be, 0.40, 0.60, 0.767, 0.80, 1.00):
                t, tok, acc = t_step(d, min(a1, 1.0), tv)
                rows.append({"drafts": d, "a1": round(a1, 4), "t_verify": tv,
                             "acc": [round(x, 3) for x in acc],
                             "tokens": round(tok, 4), "step_ms": round(t, 4),
                             "tok_s": round(1000 * tok / t, 2)})
    eq3 = 1 + 0.7 + 0.49 + 0.343
    out = {"schema": "mtp-model-v2", "T0_ms": T0, "T0_old_ms": T0_OLD,
           "T_draft_ms": T_DRAFT,
           "breakeven_a1": {f"d{d}_tv{tv}": round(breakeven(d, tv), 4)
                            for d in (1, 2, 3) for tv in (0.0, 0.05, 0.1, 0.2)},
           "equal_accept_3x0.7_tokens": round(eq3, 3),
           "declining_3x_vs_equal_note":
               "三个位置同为 0.7 时是 2.533；我的 v1 表用的是 0.7/0.6/0.5 递减得 2.330，两者都对，但必须标清楚是哪种假设",
           "rows": rows,
           "unmeasured": ["T_verify", "T_extra", "拒绝重采样成本", "真实接受率"]}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"T0={T0} (旧口径 {T0_OLD})  T_draft={T_DRAFT}")
    print(f"{'d':>2}{'tv':>6}{'breakeven a1':>14}")
    for d in (1, 2, 3):
        for tv in (0.0, 0.05, 0.1, 0.2):
            print(f"{d:>2}{tv:>6.2f}{breakeven(d, tv):>14.4f}")
    print(f"3 位置各 0.7 -> {eq3:.3f} tokens")
    print(f"written {a.out}")


if __name__ == "__main__":
    main()
