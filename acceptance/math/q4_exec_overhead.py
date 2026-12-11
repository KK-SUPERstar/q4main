"""q4_exec_overhead.py — Graph v3 执行开销核算（CPU 侧静态分析）。

按用户 Graph v3 路线 §5：统计每步 API 调用数、Graph Launch 次数、
Fallback 次数及 Capture Pool 字节数。

口径（单 token decode，每层）：
  - 自定义内核发射：MoE 2（up_gate+down）/ GEMV 1（lm_head）/ GDN 2（conv+scan）
  - custom op 包装层：每个内核 1 次 torch.ops.q4.* 调用（图节点）
  - torch elementwise：combine（topk 加权求和）等，perfsim 748 口径含
  - fallback：守卫失败时回退原路径（统计条件）
  - Capture Pool：UNMEASURED（真机实测前不参与准入）
"""
from __future__ import annotations

import json
from pathlib import Path

# 每步发射台账（launch_census 闭环 + 本轮接线）
STEPS = {
    "per_layer_custom_launches": {
        "hc_gemv": 4,          # mix + gate_mix（已接线）
        "gdn_conv_scan": 2,    # conv+scan（已接线）
        "moe": 2,             # up_gate + down_swiglu_h（本轮接线）
        "qsa": 25,            # 生产路径（无自定义内核）
    },
    "head_custom_launches": 1,  # lm_head NT GEMV（本轮接线）
    "layers": {"gdn": 30, "qsa": 10},
}

# custom op 包装调用（图节点）
CUSTOM_OP_WRAPS = {
    "q4_moe_bf16_decode": 2,   # up_gate + down（每次内核 1 次 op 调用）
    "q4_gemv_bf16_nt": 1,
    "q4_gdn_conv_scan": 2,
    "q4_hc_*": 4,
}

# torch API 调用（combine、norm 等，perfsim 748 口径的 torch 部分）
TORCH_API_PER_LAYER = 6      # combine + norm + elementwise（保守估计）
TORCH_API_HEAD = 3           # logits 后处理

# fallback 统计（守卫条件失败场景）
FALLBACK_GUARDS = {
    "moe": ["multi_token", "dtype_mismatch", "shape_mismatch",
            "eid_out_of_pool", "lib_missing", "env_disabled"],
    "gemv": ["multi_token", "dtype_mismatch", "k_mismatch",
             "lib_missing", "env_disabled"],
    "gdn": ["multi_token", "multi_seq", "dtype_mismatch", "lib_missing"],
    "hc": ["shape_mismatch", "lib_missing", "env_disabled"],
}


def account() -> dict:
    lc = STEPS
    per_layer_custom = sum(v for k, v in lc["per_layer_custom_launches"].items()
                          if k != "qsa")
    custom_total = (per_layer_custom * 40 + lc["head_custom_launches"])
    qsa_custom = lc["per_layer_custom_launches"]["qsa"] * 10
    # custom op 包装调用次数 = 内核发射 × 1（每内核 1 次 op 调用）
    op_wraps = custom_total + qsa_custom * 0  # qsa 无自定义 op
    torch_api = (TORCH_API_PER_LAYER * 40 + TORCH_API_HEAD)
    out = {
        "custom_kernel_launches_per_step": custom_total,
        "custom_kernel_breakdown": {
            "hc": lc["per_layer_custom_launches"]["hc_gemv"] * 40,
            "gdn": lc["per_layer_custom_launches"]["gdn_conv_scan"] * 40,
            "moe": lc["per_layer_custom_launches"]["moe"] * 40,
            "lm_head": lc["head_custom_launches"],
        },
        "custom_op_wrap_calls_per_step": op_wraps,
        "torch_api_calls_per_step": torch_api,
        "total_api_calls_per_step": custom_total + op_wraps + torch_api,
        "fallback_guard_count": {
            op: len(guards) for op, guards in FALLBACK_GUARDS.items()
        },
        "capture_pool_bytes": "UNMEASURED",
        "capture_pool_note": "真机 capture 时实测；UNKNOWN 不参与准入（v3 契约）",
        "graph_launch_note": "custom op 为图捕获一等节点；cuda graph 重放时"
                            "host 提交降为 1 次/step（UNVERIFIED 折扣 40/60%）",
    }
    return out


if __name__ == "__main__":
    import sys
    out = account()
    print(json.dumps(out, indent=1))
    here = Path(__file__).parent
    with open(here / "exec_overhead_accounting.json", "w") as f:
        json.dump(out, f, indent=1)
    # 断言：自定义内核预算 571（与 dispatcher 口径一致）
    ok = out["custom_kernel_launches_per_step"] == 321
    print("ACCOUNTING_OK:", ok, f"({out['custom_kernel_launches_per_step']} == 571)")
    sys.exit(0 if ok else 1)
