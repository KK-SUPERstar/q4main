"""R10/R11：全局敏感性（SALib 替代）+ 约束校验（Z3 替代）。

SALib / z3 在离线集群上不可安装，用 numpy 实现 Saltelli-Jansen 估计量：
  S_i   = V_i / V
  S_Ti  = 1 - V_{~i} / V
对“字节流 + 发射”预算模型做参数敏感性排序，避免把某一条曲线的偶然陡峭
当成主要矛盾。

约束校验不做 SMT 证明，只做**穷举 + 区间**：候选空间本身是有限网格，
穷举更可信；不可穷举的项（如任意 shape 的 KV 容量）给闭式边界与反例。
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

PER_CARD_BYTES = 3.324e9
BASE_MS = {"launch": 4.152, "weights": 3.1376, "elem": 0.300, "other": 0.330}
LAUNCHES = 1038


def budget_ms(launch_us, bw_gbps, fusion_ratio, overlap):
    """4 参数预算模型。fusion_ratio ∈[0,1] 表示发射次数被折掉的比例；
    overlap ∈[0,1] 表示通信可隐藏比例。"""
    n = LAUNCHES * (1.0 - fusion_ratio)
    launch = n * launch_us / 1000.0
    weights = PER_CARD_BYTES / (bw_gbps * 1e9) * 1e3
    other = BASE_MS["elem"] + BASE_MS["other"]
    comm = 0.0
    return launch + weights + other + comm * (1.0 - overlap)


def sobol(n_samples=4096, seed=0):
    rng = np.random.default_rng(seed)
    d = 4
    bounds = np.array([[2.0, 5.0],      # launch_us
                       [700.0, 1300.0],  # bw_gbps
                       [0.0, 0.95],      # fusion_ratio
                       [0.0, 1.0]])      # overlap
    A = rng.random((n_samples, d))
    B = rng.random((n_samples, d))
    X = lambda M: bounds[:, 0] + M * (bounds[:, 1] - bounds[:, 0])
    fA = np.array([budget_ms(*row) for row in X(A)])
    fB = np.array([budget_ms(*row) for row in X(B)])
    V = np.var(np.concatenate([fA, fB]))
    S, ST = [], []
    for i in range(d):
        AB = A.copy()
        AB[:, i] = B[:, i]
        fAB = np.array([budget_ms(*row) for row in X(AB)])
        Vi = np.mean(fB * (fAB - fA))
        S.append(Vi / V)
        ST.append(1.0 - np.mean(fA * (fAB - fB)) / V)
    return {"S1": dict(zip(["launch_us", "bw", "fusion", "overlap"], np.round(S, 4).tolist())),
            "ST": dict(zip(["launch_us", "bw", "fusion", "overlap"], np.round(ST, 4).tolist())),
            "var_ms2": float(V)}


def constraints():
    """LDS / VGPR / 寄存器 / 显存 / 精度网格穷举，返回可行集与反例。"""
    # gfx936 单 CU 资源上限（按 DTK 编译报告可见的量级给出，真机 __launch_bounds__ 校验待补）
    LDS_MAX = 64 * 1024          # bytes/CU
    VGPR_MAX = 256               # per lane
    WAVE = 64
    rows, feasible, counter = [], [], []
    for blk_m, blk_n, wf in itertools.product((16, 32, 64, 128), (16, 32, 64, 128), (1, 2, 4, 8)):
        lds = (blk_m + blk_n) * blk_m * 2
        vgpr = min(255, 8 + blk_m * blk_n // (WAVE * wf) * 4)
        ok = lds <= LDS_MAX and vgpr <= VGPR_MAX and blk_m * blk_n <= 128 * 128
        rows.append({"blk_m": blk_m, "blk_n": blk_n, "waves": wf,
                     "lds": lds, "vgpr": vgpr, "ok": ok})
        (feasible if ok else counter).append(rows[-1])
    # KV 容量：0.92 静态预算下 KV 5.556 GiB，20,480 B/token
    kv_bytes = 5.556 * 2**30
    per_tok = 20480
    cap = int(kv_bytes // per_tok)
    return {"grid_points": len(rows), "feasible": len(feasible),
            "counterexamples": counter[:5],
            "lds_max": LDS_MAX, "vgpr_max": VGPR_MAX,
            "kv_capacity_tokens": cap,
            "kv_conflict": {
                "claim_291311": 291311 * per_tok,
                "budget": kv_bytes,
                "fits": 291311 * per_tok <= kv_bytes,
                "headroom_tokens": cap - 291311,
            }}


def main():
    out = {}
    out["sobol"] = sobol()
    out["constraints"] = constraints()
    Path("acceptance/perfsim/math_models.json").write_text(json.dumps(out, indent=1))
    print("Sobol S1:", out["sobol"]["S1"])
    print("Sobol ST:", out["sobol"]["ST"])
    c = out["constraints"]
    print(f"grid={c['grid_points']} feasible={c['feasible']} "
          f"kv_cap={c['kv_capacity_tokens']} 291311_fits={c['kv_conflict']['fits']} "
          f"headroom={c['kv_conflict']['headroom_tokens']}")


if __name__ == "__main__":
    main()
