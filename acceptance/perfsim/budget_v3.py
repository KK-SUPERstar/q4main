#!/usr/bin/env python3
"""budget_v3.py — 200 tok/s 的带宽预算：必要条件 vs 充分条件（整改第 3/4 条）。

结构：
  A) 必要条件：B_min = 3.324 GB / 5 ms = 664.8 GB/s（用户指正：非充分）。
  B) 充分条件分解：5 ms = 权重流时间 + 不可隐藏开销（发射 + 元素级 + 其他
     + RCCL 通信 + GDN 状态读写 + 采样）。对每个基线组合给出：
     - 在 1.35 TB/s HBM 下的权重流最短时间；
     - 单 token 总时长的解析下界（= 权重最短 + 不可隐藏开销）；
     - 与 200 tok/s（5 ms）的缺口。
  C) 用户示例复核：额外开销 1.5 ms → 窗口 3.5 ms → 949.7 GB/s。
通信延迟 15 µs 与 Graph 折扣均为 UNMEASURED，逐项标注。
"""
import json

PER_CARD_BYTES = 3.324e9
HBM_TBPS = 1.35
TARGET_MS = 5.0
ELEM_MS = 0.300
OTHER_MS = 0.330
GDN_STATE_B = 30.70 * 2**20
STATE_RW_MS = GDN_STATE_B * 2 / (HBM_TBPS * 1e12) * 1000.0
AR_ALPHA_US = 15.0            # UNMEASURED
AR_PER_STEP = 4 * 40
MOE_A2A_US = 30.0             # UNMEASURED
MOE_A2A_MS = MOE_A2A_US * 40 / 1000.0
SAMPLING_MS = 0.05            # 采样+调度常数项（UNMEASURED，占位）

WEIGHT_MIN_MS = PER_CARD_BYTES / (HBM_TBPS * 1e12) * 1000.0


def comm_ms(overlap):
    raw = AR_PER_STEP * AR_ALPHA_US / 1000.0 + MOE_A2A_MS
    return 0.0 if overlap else raw


def analyze(launches, per_us, overlap, label):
    launch_ms = launches * per_us / 1000.0
    unhide = launch_ms + ELEM_MS + OTHER_MS + comm_ms(overlap) + STATE_RW_MS + SAMPLING_MS
    total_min = WEIGHT_MIN_MS + unhide
    req_bw = PER_CARD_BYTES / ((TARGET_MS - unhide) / 1000.0) / 1e9 \
        if unhide < TARGET_MS else None
    return {"label": label, "launches": launches, "per_us": per_us, "overlap": overlap,
            "launch_ms": round(launch_ms, 3), "comm_ms": round(comm_ms(overlap), 3),
            "state_ms": round(STATE_RW_MS, 4), "unhideable_ms": round(unhide, 3),
            "weight_min_ms": round(WEIGHT_MIN_MS, 3),
            "total_min_ms": round(total_min, 3),
            "max_tok_s_at_hbm1350": round(1000.0 / total_min, 2),
            "required_bw_for_200": None if req_bw is None else round(req_bw, 1),
            "gap_to_5ms": round(total_min - TARGET_MS, 3)}


def main():
    rows = [
        analyze(1108, 4.0, False, "P_已接线_无重叠"),
        analyze(1108, 4.0, True, "P_已接线_重叠"),
        analyze(748, 4.0, False, "F_748_无重叠"),
        analyze(748, 4.0, True, "F_748_重叠"),
        analyze(748, 2.4, True, "F_748_g40_重叠"),
        analyze(748, 1.6, True, "F_748_g60_重叠"),
    ]
    # 用户示例复核
    sample = {"h_extra": 1.5, "window_ms": 3.5,
              "required_gbps": round(PER_CARD_BYTES / 3.5e-3 / 1e9, 1)}
    out = {
        "necessary": {"bytes": PER_CARD_BYTES, "bw_min_gbps": 664.8,
                      "status": "必要条件，非充分（用户 2026-12-11 指正）"},
        "user_sample_check": sample,
        "sufficient_rows": rows,
        "conclusion": "在 1.35 TB/s HBM 下，200 tok/s 要求不可隐藏开销 ≤ "
                      f"{TARGET_MS - WEIGHT_MIN_MS:.3f} ms；任何行 total_min_ms > 5 均不可达。",
        "unmeasured": ["AR 15us", "MoE a2a 30us", "sampling 0.05ms", "graph 折扣 2.4/1.6us"],
    }
    json.dump(out, open("acceptance/perfsim/budget_v3.json", "w"), indent=1, ensure_ascii=False)
    print(f"权重流最短(1.35TB/s) = {WEIGHT_MIN_MS:.3f} ms；"
          f"200 tok/s 允许的不可隐藏开销 ≤ {TARGET_MS - WEIGHT_MIN_MS:.3f} ms")
    print(f"用户示例复核：h=1.5ms → 窗口 3.5ms → 需 {sample['required_gbps']} GB/s")
    print("== 充分条件逐基线（总时长下界 = 权重最短 + 不可隐藏）==")
    for r in rows:
        verdict = "可达" if r["total_min_ms"] <= TARGET_MS else "不可达"
        print(f"  {r['label']:<18} launch={r['launch_ms']:.3f} comm={r['comm_ms']:.3f} "
              f"state={r['state_ms']:.4f} -> 不可隐藏={r['unhideable_ms']:.3f} "
              f"总={r['total_min_ms']:.3f}ms = {r['max_tok_s_at_hbm1350']:.1f} tok/s [{verdict}]")
    print("written acceptance/perfsim/budget_v3.json")


if __name__ == "__main__":
    main()
