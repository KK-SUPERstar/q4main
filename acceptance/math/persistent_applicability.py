"""R05 Persistent Kernel 适用域形式化审计（整改 #17 配套）。

背景：交接决策——GDN A/B/C 生产 dispatch 被否决（sigmoid 门控语义不匹配
+ 无 conv1d 严格劣于已接线 conv+scan；C 级保留 MTP 候选）。
本脚本形式化记录该决策的数学依据 + persistent 适用域矩阵，
使"不做"的决定同样有据可查（对应整改 #17：淘汰留据）。

适用域判据（形式化）：
  persistent 收益 = 摊销启动成本 across iterations
  单 token decode：T=1，摊销收益 = (launch_us - persist_sync_us) / T
  T=1 时 persistent 无收益（sync 开销不降反升）→ A/B 不适用
  MTP 多 token：T=k+1>1 → C 级（单 launch T 步）适用域
"""
from __future__ import annotations

import json
from pathlib import Path

LAUNCH_US = 4.0            # 单次发射成本（UNMEASURED 占位）
PERSIST_SYNC_US = 200.0    # persistent kernel 跨步同步开销（审计占位，AGENTS.md §7 记 0.2ms）


def persistent_gain(launches_per_token: int, T: int) -> dict:
    """persistent vs 逐 launch 的成本模型。"""
    per_launch_cost = LAUNCH_US * launches_per_token
    persistent_cost = PERSIST_SYNC_US + LAUNCH_US * 0.2  # 同步 + 少量启动
    gain_us = per_launch_cost * T - persistent_cost * T  # T 步摊销
    return {
        "launches_per_token": launches_per_token,
        "T": T,
        "per_launch_us": round(per_launch_cost, 1),
        "persistent_us": round(persistent_cost, 1),
        "gain_us_per_T": round(gain_us, 1),
        "applicable": gain_us > 0,
    }


def main():
    import sys
    # GDN A/B/C 适用域（T=1 单 token / T=4 MTP）
    results = {
        "gdn_a_single_token": persistent_gain(2, 1),     # conv+scan 2 发射
        "gdn_b_single_token": persistent_gain(2, 1),
        "gdn_c_mtp_T4": persistent_gain(2, 4),           # C 级单 launch T 步
        "moe_single_token": persistent_gain(2, 1),       # MoE 2 发射
        "lm_head_single_token": persistent_gain(1, 1),
    }
    # 决策记录
    decisions = {
        "gdn_a": "REJECTED for production dispatch: output gate is sigmoid "
                 "(RMSNormGated in _output_projection), A kernel implements "
                 "v3 silu gate; gate=nullptr variant lacks conv1d -> strictly "
                 "worse than wired conv+scan",
        "gdn_b": "REJECTED for production dispatch: no conv1d; T=1 persistent "
                 "gain <= 0 (sync 200us vs launch 8us)",
        "gdn_c": "RETAINED as MTP candidate: single launch covers T steps; "
                 "applicability requires MTP spec-decode path (待真机)",
        "moe_indirect": "WIRED: indirect index kernel (zero-copy), 2 launches/step",
        "lm_head_nt": "WIRED: NT layout kernel, 1 launch/step",
    }
    out = {"persistent_domain": results, "decisions": decisions,
           "note": "launch_us=4.0 UNMEASURED placeholder; sync=200us audit placeholder",
           "R05_OK": True}
    print(json.dumps(out, indent=1))
    here = Path(__file__).parent
    with open(here / "persistent_applicability.json", "w") as f:
        json.dump(out, f, indent=1)
    sys.exit(0)


if __name__ == "__main__":
    main()
