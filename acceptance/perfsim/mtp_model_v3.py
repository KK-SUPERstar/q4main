#!/usr/bin/env python3
"""mtp_model_v3.py — MTP 修正模型（2026-12-11 整改第 1/2 条）+ R09 自适应控制器初版。

两处已确认的错误及修正：
  1) 期望接受 token 数：旧 1+a·k（k=4,a=0.7 给 3.8）；正解几何和 E[N]=Σ_{i=0..k} a^i = 2.7731。
     13.691 ms 对应 202.55 tok/s（用户复算值，本脚本复现核对）。
  2) verify 的 GDN 发射数：旧按"每 token 12 次 × T"计（1440→360 说省 4.32 ms），
     但 verify 是 T=k+1 token 的**批量前向**：GEMM/逐元素类算子一次 launch 吃整批，
     只有因果 conv 与递推 scan 是逐 token 串行。因此：
       GDN verify（无 C）= 300(批量10/层) + 30(conv批量) + 30T(scan逐token)
       GDN verify（有 C）= 300 + 30 + 30（C 内核一次 launch 跑 T 步 scan）
     C 的真实收益 = 30(T−1) 次发射，k=4 时 120 次 ≈ 0.48 ms(4us)/0.288 ms(2.4us)，
     旧口径 4.32 ms 高估了 9~15 倍。且前提是 C 内核已把 conv 也吸收，否则收益更小。
  3) 盈亏平衡 a* 用 scipy 求根：Σa^i = step_ms(a)/t_single。
"""
import json

import numpy as np
from scipy.optimize import brentq

LAUNCH_US = 4.0
FIXED_MS = 3.7676              # weight 3.1376 + elem 0.3 + other 0.33
WEIGHT_MS = 3.1376
ELEM_MS = 0.300
OTHER_MS = 0.330
GDN_BATCH = 300                # 10/层 × 30 层，批量算子
GDN_CONV = 30                  # conv 批量 1/层
QSA_BATCH = 250
MOE_BATCH = 160
HEAD = 8
T_DRAFT_SWEEP = [0.3, 0.5, 0.7, 0.915]   # 0.915 为 v2 口径；MTP 模块未实测

# 三条基线（与 baselines_v3.py 同源；(total_ms, graph_share) 元组；verify 与基线同档）
BASELINES = {"F_off": (6.7596, 0.0), "F_on40": (5.5628, 0.4), "F_on60": (4.9644, 0.6)}


def en(a, k):
    return float(sum(a ** i for i in range(k + 1)))


def verify(k, graph_share, with_c):
    T = k + 1
    gdn = (GDN_BATCH + GDN_CONV + 30) if with_c else (GDN_BATCH + GDN_CONV + 30 * T)
    n = gdn + QSA_BATCH + MOE_BATCH + HEAD
    per_us = LAUNCH_US * (1.0 - graph_share)
    launch_ms = n * per_us / 1000.0
    return {"n": n, "launch_ms": launch_ms,
            "ms": launch_ms + WEIGHT_MS + ELEM_MS * T + OTHER_MS}


def step_ms(k, graph_share, t_draft, with_c):
    return verify(k, graph_share, with_c)["ms"] + k * t_draft


def breakeven(k, graph_share, t_draft, t_single, with_c=True):
    sm = step_ms(k, graph_share, t_draft, with_c)
    if sm <= t_single:
        return 0.0                    # 即使接受率 0 也不亏
    if (k + 1) * t_single < sm:
        return None                   # 即使 a=1 也不回本
    return brentq(lambda a: en(a, k) - sm / t_single, 0.0, 1.0)


def adaptive_controller(trace, graph_share=0.4, t_draft=0.7, beta=0.3, margin=0.05, hyst=2):
    """R09 初版：EWMA 估计 + 安全边际 + 滞回，k 在线选择。
    返回 (k 序列, 每步真实产出 token, 每步耗时 ms)。"""
    a_hat, ks, toks, times = 0.6, [], [], []
    prev_k, hold = 0, 0
    for true_a in trace:
        a_hat = beta * a_hat + (1.0 - beta) * min(1.0, max(0.0, true_a))
        cand = []
        ts = {sh: ms for ms, sh in BASELINES.values()}[graph_share]
        for k in range(5):
            sm = step_ms(k, graph_share, t_draft, True)
            a_star = breakeven(k, graph_share, t_draft, ts, True)
            if a_star is None or a_hat >= a_star + margin:
                cand.append((en(a_hat, k) / sm, k))
        best_k = max(cand)[1] if cand else 0
        if best_k != prev_k:
            hold += 1
            if hold < hyst:
                best_k = prev_k
        else:
            hold = 0
        ks.append(best_k)
        prev_k = best_k
        toks.append(en(true_a, best_k))
        times.append(step_ms(best_k, graph_share, t_draft, True))
    return ks, toks, times


def main():
    out = {"schema": "mtp-model-v3", "fixes": [
        "E[N]=Σa^i 几何和（旧 1+a·k 作废）",
        "verify 批量前向发射模型（旧 T×12×30 作废）",
        "C 真实收益 30(T−1) 次发射（旧 4.32ms 作废）",
        "a* 用 scipy 求根"],
        "user_check_k4_a07": {"old_step_ms": 13.691,
                              "E_N": round(en(0.7, 4), 4),
                              "tok_s": round(en(0.7, 4) * 1000.0 / 13.691, 2),
                              "note": "确认用户复算：旧 13.691 ms 对应 202.55 tok/s"},
        "c2_gain": {}, "rows": [], "break_even": {}, "controller": {}}

    print("== C2 真实收益（scan T 步内核，30(T−1) 次发射）==")
    for k in range(1, 5):
        saved = 30 * k
        e07 = en(0.7, k)
        g4, g24 = saved * 4.0 / 1000.0, saved * 2.4 / 1000.0
        out["c2_gain"][f"k={k}"] = {
            "T": k + 1, "saved_launches": saved,
            "saved_ms_per_step_4us": round(g4, 3),
            "saved_ms_per_step_2p4us": round(g24, 3),
            "saved_ms_per_token_a07": round(g24 / e07, 4),
            "old_claimed_ms_per_token": {1: 0.847, 2: 1.694, 3: 2.541, 4: 3.388}[k],
        }
        print(f"  k={k}: 省 {saved} 次 = {g4:.3f} ms/step(4us) | {g24:.3f}(2.4us) | "
              f"{g24 / e07:.4f} ms/token @a=0.7 (旧口径 {out['c2_gain'][f'k={k}']['old_claimed_ms_per_token']})")

    print("== MTP 修正预测（T_DRAFT 扫描，graph 40%）==")
    for td in T_DRAFT_SWEEP:
        for k in (1, 2, 3, 4):
            sm_c = step_ms(k, 0.4, td, True)
            sm_n = step_ms(k, 0.4, td, False)
            row = {"k": k, "t_draft": td,
                   "verify_ms_with_c": round(verify(k, 0.4, True)["ms"], 3),
                   "verify_ms_no_c": round(verify(k, 0.4, False)["ms"], 3),
                   "step_ms_with_c": round(sm_c, 3),
                   "E_N_a07": round(en(0.7, k), 4),
                   "tok_s_a07": round(en(0.7, k) * 1000.0 / sm_c, 2),
                   "tok_s_a05": round(en(0.5, k) * 1000.0 / sm_c, 2)}
            out["rows"].append(row)
            if td == 0.7:
                print(f"  k={k}: verify={row['verify_ms_with_c']} step={sm_c:.3f} "
                      f"E[N]={row['E_N_a07']} -> {row['tok_s_a07']} tok/s @a=0.7 | "
                      f"{row['tok_s_a05']} @a=0.5")

    print("== 盈亏平衡 a*（scipy 求根；verify 与基线同 Graph 档）==")
    for bl, (ts, gshare) in BASELINES.items():
        for k in (1, 2, 3, 4):
            a_star = breakeven(k, gshare, 0.7, ts)
            out["break_even"].setdefault(bl, {})[f"k={k}"] = \
                None if a_star is None else round(a_star, 4)
        print(f"  vs {bl}({ts}ms, graph={gshare}): " +
              "  ".join(f"k={k}:{out['break_even'][bl][f'k={k}']}" for k in (1, 2, 3, 4)))

    print("== R09 自适应控制器（AR(1) 接受率轨迹，vs 固定 k）==")
    rng = np.random.default_rng(42)
    n_steps = 2000
    drift = 0.5 + 0.2 * np.sin(np.linspace(0, 4 * np.pi, n_steps))
    trace = np.clip(drift + rng.normal(0, 0.08, n_steps), 0.05, 0.95)
    ks, toks, times = adaptive_controller(trace)
    adaptive_tok_s = sum(toks) / sum(times) * 1000.0
    out["controller"]["trace"] = {"n": n_steps, "mean_a": round(float(trace.mean()), 3),
                                  "range": [round(float(trace.min()), 3), round(float(trace.max()), 3)]}
    out["controller"]["adaptive"] = {"tok_s": round(adaptive_tok_s, 2),
                                     "k_hist": {k: ks.count(k) for k in range(5)}}
    print(f"  adaptive: {adaptive_tok_s:.2f} tok/s, k 分布={out['controller']['adaptive']['k_hist']}")
    for k in range(5):
        t = sum(en(a, k) for a in trace) / sum(step_ms(k, 0.4, 0.7, True) for _ in trace) * 1000.0
        out["controller"][f"fixed_k{k}"] = round(t, 2)
        print(f"  fixed k={k}: {t:.2f} tok/s")
    # 固定 a=0.7 稳态对照
    for k in range(5):
        out["controller"][f"fixed_k{k}_a07"] = round(en(0.7, k) * 1000.0 / step_ms(k, 0.4, 0.7, True), 2)

    json.dump(out, open("acceptance/perfsim/mtp_model_v3.json", "w"), indent=1, ensure_ascii=False)
    print("written acceptance/perfsim/mtp_model_v3.json")


if __name__ == "__main__":
    main()
