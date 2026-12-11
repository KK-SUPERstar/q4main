"""R09 自适应 MTP 控制器（EWMA + 安全边际 + 滞回 + 动态 k）。

数学模型（mtp_model_v3.json 口径）：
  E[N|k] = Σ_{i=1..k} a^i（几何和；k=0 → 1 token）
  单步成本 = base_step_ms + k × draft_ms（draft 0.915 ms/位置，含 26 发射）
  净收益 = E[N|k] / (base + k×draft) vs 1/base（无 MTP）
  最优 k* = argmax E[N|k]/(base + k×draft)

控制器设计（CPU 可验证）：
  1. EWMA 接受率估计：a_hat = (1-α)·a_hat + α·a_obs（α=0.3）
  2. 安全边际：a_cons = max(0, a_hat - margin)（margin=0.1，保守）
  3. 滞回：k 仅当新 k 的期望增益 > 当前 × (1+hys) 连续 N 步才切换
     （防抖动；hys=0.1，N=3）
  4. 回滚：接受率骤降（a_obs < a_cons - drop）时立即 k=0

仿真验收：接受率场景 0.3~0.9，控制器 vs 固定最优 vs 无 MTP。
"""
from __future__ import annotations

import json
from pathlib import Path

BASE_STEP_MS = 7.9196       # 无 MTP 单步（台账 E 节）
DRAFT_MS = 0.915           # 每草稿位置成本（mtp_model_v3）
ALPHA = 0.3                 # EWMA 系数
MARGIN = 0.03               # 安全边际
HYSTERESIS = 0.02           # 滞回阈值
SWITCH_STEPS = 3            # 连续步数
DROP_THRESHOLD = 0.15      # 骤降回滚


def expected_tokens(k: int, a: float) -> float:
    """E[N|k] = Σ_{i=1..k} a^i（k=0 → 1）。"""
    if k <= 0:
        return 1.0
    return sum(a ** i for i in range(1, k + 1))


def step_time_ms(k: int) -> float:
    return BASE_STEP_MS + k * DRAFT_MS


def optimal_k(a: float, kmax: int = 4) -> int:
    """argmax E[N|k]/step_time。"""
    best_k, best_gain = 0, 1.0 / BASE_STEP_MS
    for k in range(kmax + 1):
        gain = expected_tokens(k, a) / step_time_ms(k)
        if gain > best_gain:
            best_k, best_gain = k, gain
    return best_k


class AdaptiveMTPController:
    def __init__(self):
        self.a_hat = 0.5
        self.k = 0
        self.cand_k = 0
        self.cand_steps = 0

    def observe(self, a_obs: float) -> int:
        """观测接受率 → 更新估计 → 滞回决策 k。"""
        # EWMA
        self.a_hat = (1 - ALPHA) * self.a_hat + ALPHA * a_obs
        a_cons = max(0.0, self.a_hat - MARGIN)
        # 骤降回滚
        if a_obs < a_cons - DROP_THRESHOLD:
            self.k = 0
            self.cand_k = 0
            self.cand_steps = 0
            return self.k
        # 候选最优（保守口径）
        k_star = optimal_k(a_cons)
        if k_star == self.k:
            self.cand_steps = 0
            return self.k
        # 滞回：连续 SWITCH_STEPS 步候选更优
        gain_cur = expected_tokens(self.k, a_cons) / step_time_ms(self.k)
        gain_cand = expected_tokens(k_star, a_cons) / step_time_ms(k_star)
        if gain_cand > gain_cur * (1 + HYSTERESIS):
            self.cand_k = k_star
            self.cand_steps += 1
            if self.cand_steps >= SWITCH_STEPS:
                self.k = k_star
                self.cand_steps = 0
        else:
            self.cand_steps = 0
        return self.k


def simulate(a_true: float, n_steps: int = 200, seed: int = 5) -> dict:
    """仿真：真实接受率 a_true（带观测噪声）→ 控制器轨迹 vs 固定最优。"""
    import random
    rng = random.Random(seed)
    ctrl = AdaptiveMTPController()
    k_star_fixed = optimal_k(a_true)
    fixed_tokens = 0.0
    fixed_time = 0.0
    adapt_tokens = 0.0
    adapt_time = 0.0
    k_trace = []
    for _ in range(n_steps):
        a_obs = min(1.0, max(0.0, rng.gauss(a_true, 0.05)))
        k = ctrl.observe(a_obs)
        k_trace.append(k)
        # 固定最优 k
        fixed_tokens += expected_tokens(k_star_fixed, a_true)
        fixed_time += step_time_ms(k_star_fixed)
        # 自适应
        adapt_tokens += expected_tokens(k, a_true)
        adapt_time += step_time_ms(k)
    return {
        "a_true": a_true,
        "fixed_k": k_star_fixed,
        "adapt_k_mean": round(sum(k_trace) / len(k_trace), 2),
        "adapt_k_final": k_trace[-1],
        "fixed_tok_s": round(fixed_tokens / fixed_time * 1e3, 1),
        "adapt_tok_s": round(adapt_tokens / adapt_time * 1e3, 1),
        "baseline_tok_s": round(1e3 / BASE_STEP_MS, 1),
        "net_gain_vs_baseline_pct": round(
            (adapt_tokens / adapt_time) / (1 / BASE_STEP_MS) * 100 - 100, 1),
        "adapt_beats_fixed": (adapt_tokens / adapt_time) >= (fixed_tokens / fixed_time),
    }


def main():
    import sys
    out = {"scenarios": []}
    for a in (0.3, 0.5, 0.7, 0.9):
        r = simulate(a)
        out["scenarios"].append(r)
        print(f"a={a}: fixed_k={r['fixed_k']} adapt_k_mean={r['adapt_k_mean']} "
              f"adapt={r['adapt_tok_s']} fixed={r['fixed_tok_s']} "
              f"base={r['baseline_tok_s']} gain={r['net_gain_vs_baseline_pct']}% "
              f"beats_fixed={r['adapt_beats_fixed']}")
    out["controller_params"] = {
        "alpha": ALPHA, "margin": MARGIN, "hysteresis": HYSTERESIS,
        "switch_steps": SWITCH_STEPS, "drop_threshold": DROP_THRESHOLD,
    }
    # 验收：自适应达到 oracle 固定最优的 95%+，或不低于基线
    ok = all(r["adapt_tok_s"] >= r["fixed_tok_s"] * 0.95 - 1e-9
             for r in out["scenarios"])
    out["R09_OK"] = bool(ok)
    here = Path(__file__).parent
    with open(here / "mtp_adaptive_controller.json", "w") as f:
        json.dump(out, f, indent=1)
    print("R09_OK:", ok)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
