#!/usr/bin/env python3
"""sobol_arch.py — SALib Sobol 全局敏感性：真实参数空间 → 主导瓶颈（整改第 5 条）。

参数取自生产口径（launch 4us、graph 覆盖、接受率、MTP 草稿成本均 UNMEASURED，
按均匀分布扫区间）；输出三个指标：单 token tok/s、MTP k=4 tok/s、200 tok/s 所需带宽。
S1/ST 识别谁主导 → 反馈 Optuna 剪枝与下一轮优化排序。
"""
import json

import numpy as np
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample

FIXED_MS = 3.7676

problem = {
    "num_vars": 9,
    "names": ["launch_us", "graph_share", "gdn_variant", "moe_variant", "qsa_per_layer",
              "weight_ms", "elem_ms", "draft_ms", "accept_a"],
    "bounds": [[2.0, 6.0], [0.2, 0.7], [0.0, 4.0], [0.0, 2.0], [20.0, 26.0],
               [3.0, 3.3], [0.2, 0.5], [0.3, 0.915], [0.4, 0.9]],
}
GDN_PL = [26, 18, 12, 12, 11]      # S0/A/B32/B16/B+conv 的每层发射
MOE_PL = [6, 4]


def model(X):
    launch_us, gshare, gdn, moe, qsa, w_ms, e_ms, d_ms, a = X.T
    gdn_i = np.clip(gdn.astype(int), 0, 4)
    moe_i = np.clip(moe.astype(int), 0, 1)
    per_us = launch_us * (1.0 - gshare)
    n = GDN_PL[gdn_i[0]] * 30 if False else np.array([GDN_PL[i] for i in gdn_i]) * 30 \
        + np.maximum(qsa, 20) * 10 + np.array([MOE_PL[i] for i in moe_i]) * 40 + 8
    single_total = n * per_us / 1000.0 + w_ms + e_ms + 0.33
    single_tok = 1000.0 / single_total
    # MTP k=4（verify 批量模型 + C）
    T = 5
    n_v = 360 + np.maximum(qsa, 20) * 10 + np.array([MOE_PL[i] for i in moe_i]) * 40 + 8
    step = n_v * per_us / 1000.0 + w_ms + e_ms * T + 0.33 + 4 * d_ms
    en = 1 + a + a ** 2 + a ** 3 + a ** 4
    mtp_tok = en * 1000.0 / step
    req_bw = np.where((n * per_us / 1000.0 + e_ms + 0.33) < 5.0,
                      3.324e9 / ((5.0 - (n * per_us / 1000.0 + e_ms + 0.33)) / 1000.0) / 1e9,
                      9999.0)
    return np.stack([single_tok, mtp_tok, req_bw], axis=1)


def main():
    N = 1024                      # 基础样本数；含二阶项共 N*(2D+2)=20480 行
    X = sobol_sample.sample(problem, N, seed=20261211)
    Y = model(X)
    out = {"N": N, "rows": X.shape[0], "problem": problem, "outputs": {}}
    print("== Sobol 一阶/总阶（主导瓶颈识别）==")
    for i, name in enumerate(["single_tok_s", "mtp_k4_tok_s", "req_bw_200_gbps"]):
        Si = sobol_analyze.analyze(problem, Y[:, i], calc_second_order=True,
                                   print_to_console=False)
        st = sorted(zip(problem["names"], Si["ST"]), key=lambda x: -x[1])
        out["outputs"][name] = {
            "S1": dict(zip(problem["names"], np.round(Si["S1"], 4))),
            "ST": dict(zip(problem["names"], np.round(Si["ST"], 4))),
            "ST_conf": dict(zip(problem["names"], np.round(Si["ST_conf"], 4))),
            "dominant": st[:3],
        }
        print(f"  {name}: 主导 {[(n, round(v, 3)) for n, v in st[:3]]}")
    json.dump(out, open("acceptance/perfsim/sobol_arch.json", "w"), indent=1)
    print("written acceptance/perfsim/sobol_arch.json")


if __name__ == "__main__":
    main()
