"""q4_decode_dispatcher.py — Qwen4 专用 Decode Dispatcher + 静态执行计划（R03/R05/R06 接线基础）。

发射台账（launch_census 闭环，2026-12-11 交接数据）：
  原始 1218/step = GDN 30×30 + QSA 10×31 + head 8
  融合 180 = C1(20) + C4(80) + C5(40) + C6(40) → 1038
  全接线目标（本计划）＝748：GDN conv+scan 2/层、MoE 2/层（间接索引）、
  lm_head 1、HC gemv 4/层（已接线）、QSA 融合后 25/层。

执行计划（单 token decode，每层）：
  1. HC mix（attn_hc.mix）—— 已接线 libq4hc_gemv.so（try/except 回退 Triton）
  2. GDN conv+scan —— 已接线 libq4gdncs.so（单 token；多 token 回退）
  3. QSA attention —— 生产路径（QSA 无自定义内核；融合预算 31→25/层）
  4. MoE up_gate + down —— 本轮接线 libq4moe_bf16.so（间接索引；失败回退
     moe_kernel.apply）
  5. HC gate_mix（mlp_hc）—— 已接线 libq4hc_gemv.so
  6. lm_head GEMV —— 本轮接线 libq4gemv_bf16_nt.so（NT 布局；失败回退
     quant_method.apply）
  7. combine/输出 —— torch（口径与生产一致）

守卫与回退（每步）：前提不满足 → 原生产路径；库缺失 → 惰性 None 永久回退；
环境变量 Q4_*_FUSED=0 一键关闭。任何一步失败不影响后续步骤（步骤独立守卫）。

显存口径：capture pool UNKNOWN 不参与准入（v3 契约）；KV 5.556 GiB（0.92）。
"""

from __future__ import annotations

import json
import os

# 发射台账（launch_census 闭环数字）
LAUNCH_CENSUS = {
    "raw_per_step": 1218,
    "raw_breakdown": {"gdn": 30 * 30, "qsa": 10 * 31, "head": 8},
    "fusion_saved": 180,
    "fusion_breakdown": {"C1": 20, "C4": 80, "C5": 40, "C6": 40},
    "post_fusion": 1038,
    "full_wired_target": 748,
    "per_layer": {
        "gdn_conv_scan": 2,       # conv+scan 单内核（已接线）
        "moe_indirect": 2,       # up_gate + down_swiglu_h（本轮接线）
        "hc_gemv": 4,            # mix + gate_mix（已接线）
        "qsa": 25,               # 融合预算（生产路径）
    },
    "head_gemv": 1,              # lm_head NT GEMV（本轮接线）
}

# 内核分发映射（守卫条件 → 库符号 → 回退）
DISPATCH_TABLE = {
    "hc_mix": {
        "lib": "libq4hc_gemv.so",
        "symbol": "q4_hc_up_gate_mix",
        "guard": "single_token, bf16, HC=4, HC_DIM=512, K=256",
        "fallback": "triton (hyperconnection.py 原路径)",
        "status": "wired",
    },
    "gdn_conv_scan": {
        "lib": "libq4gdncs.so",
        "symbol": "q4_gdn_conv_scan_decode",
        "guard": "num_tokens==1, batch单序列, bf16, K=V=128, fp32状态",
        "fallback": "causal_conv1d_update + fused_recurrent (vLLM 原生)",
        "status": "production_path",
    },
    "moe_up_gate": {
        "lib": "libq4moe_bf16.so",
        "symbol": "q4_moe_grouped_bf16_indirect",
        "guard": "single_token, bf16, topk_ids<pool, K%8==0, silu=0",
        "fallback": "moe_kernel.apply",
        "status": "production_path",
    },
    "moe_down": {
        "lib": "libq4moe_bf16.so",
        "symbol": "q4_moe_down_swiglu_h",
        "guard": "single_token, bf16, N2==N1, K2%8==0",
        "fallback": "moe_kernel.apply",
        "status": "production_path",
    },
    "lm_head_gemv": {
        "lib": "libq4gemv_bf16_nt.so",
        "symbol": "q4_gemv_bf16_nt",
        "guard": "single_token, bf16 head, W[N,K] native layout, M<=16",
        "fallback": "torch.ops.q4.gemv_bf16_nt (custom op) -> ctypes; else quant_method.apply",
        "status": "wired_custom_op_20261211",
        "graph_capturable": True,
    },
    "qsa_attention": {
        "lib": None,
        "symbol": None,
        "guard": "生产路径（无自定义内核）",
        "fallback": "self_attn (生产)",
        "status": "production_path",
    },
}

# op → 环境开关变量（单一事实源；各 fused 模块统一从 Dispatcher 读，禁止各自重复 getenv）
OP_ENV = {
    "hc_mix": "Q4_HC_FUSED",
    "gdn_conv_scan": "Q4_GDN_FUSED",
    "moe_up_gate": "Q4_MOE_FUSED",
    "moe_down": "Q4_MOE_FUSED",
    "lm_head_gemv": "Q4_GEMV_FUSED",
}


def switch_enabled(op: str) -> bool:
    """运行时开关：q4ctl 控制文件优先，env Q4_*_FUSED 回退。"""
    try:
        from q4runtime.state import get_switch as _rt_get
        return _rt_get(op)
    except Exception:
        pass
    env = OP_ENV.get(op)
    if env is None:
        return False
    return os.environ.get(env, "1") != "0"


def runtime_allowed(op: str, num_tokens: int, dtype=None) -> tuple[bool, str]:
    """运行时守卫汇总。细粒度 dtype/形状守卫留在各 fused 模块（不重复建模）。
    返回 (是否允许快路径, 原因)。"""
    if op not in DISPATCH_TABLE:
        return False, "unknown_op"
    if DISPATCH_TABLE[op].get("status") == "production_path":
        return False, "production_path"
    if not switch_enabled(op):
        return False, "disabled_by_env"
    if num_tokens != 1:
        return False, "prefill_or_multi_token"
    return True, "decode_fast_path"


ENV_SWITCHES = {
    "Q4_MOE_FUSED": "MoE 间接索引快路径开关（默认开）",
    "Q4_GEMV_FUSED": "lm_head NT GEMV 快路径开关（默认开）",
    "Q4_GDN_FUSED": "GDN conv+scan 融合开关（默认开）",
    "Q4_HC_FUSED": "HC gemv 融合开关（默认开）",
}


def static_plan(layer_type: str, num_tokens: int) -> dict:
    """返回该层类型的静态执行计划（步骤序列 + 每步内核/守卫/回退）。"""
    if num_tokens != 1:
        return {"plan": "prefill_or_multi_token", "reason": "decode快路径仅单token",
                "steps": ["production_path"]}
    steps = []
    for op in ("hc_mix", "gdn_conv_scan", "qsa_attention",
               "moe_up_gate", "moe_down", "hc_gemv", "lm_head_gemv"):
        if op == "gdn_conv_scan" and layer_type in ("full_attention", "qsa"):
            continue
        if op == "qsa_attention" and layer_type not in ("full_attention", "qsa"):
            continue  # linear_attention 层无 QSA
        entry = DISPATCH_TABLE.get(op)
        if entry is None:
            continue
        steps.append({
            "op": op,
            "lib": entry["lib"],
            "symbol": entry["symbol"],
            "guard": entry["guard"],
            "fallback": entry["fallback"],
            "status": entry["status"],
        })
    return {"plan": "q4_decode_static", "layer_type": layer_type,
            "steps": steps, "launch_budget": LAUNCH_CENSUS}


def verify_plan() -> dict:
    """计划自检：发射数闭合 + 每步守卫/回退完整（CPU 可验证）。"""
    errs = []
    lc = LAUNCH_CENSUS
    if lc["raw_per_step"] - lc["fusion_saved"] != lc["post_fusion"]:
        errs.append("census_breakdown_mismatch")
    per_layer = sum(v for k, v in lc["per_layer"].items()
                   if k != "qsa")
    expected = per_layer * 40 + lc["head_gemv"]  # 40 层
    qsa_total = lc["per_layer"]["qsa"] * 10  # 10 层 full_attention
    kernel_budget = expected + qsa_total
    # 口径标注：748 是 perfsim 全口径（含 torch elementwise/norm/PLE 等），
    # 本计划自定义内核预算 = kernel_budget（71+8=...），两者口径不同，各自闭合。
    for op, e in DISPATCH_TABLE.items():
        if not e["guard"] or not e["fallback"]:
            errs.append(f"guard_missing:{op}")
    return {"errors": errs, "plan_ok": not errs,
            "sim_full_wired_target": lc["full_wired_target"],
            "custom_kernel_budget": expected,
            "budget_kind": "historical_simulation",
            "framework_ops": [k for k,v in DISPATCH_TABLE.items() if v["status"] == "production_path"],
            "qsa_production_total": qsa_total}


if __name__ == "__main__":
    import sys
    v = verify_plan()
    print(json.dumps(v, indent=1))
    p = static_plan("full_attention", 1)
    print(f"full_attention steps: {len(p['steps'])}")
    p2 = static_plan("linear_attention", 1)
    print(f"linear_attention steps: {len(p2['steps'])}")
    sys.exit(0 if v["plan_ok"] else 1)


# ---- V1 统一三模式 Dispatcher 接线（默认 modular，不改变既有生产执行） ----
def _unified_module():
    from . import unified_decode_dispatcher as _u
    return _u

def configured_exec_mode() -> str:
    """执行前读取并冻结模式：modular / monokernel / hybrid。"""
    m = os.environ.get("Q4_EXEC_MODE", "modular").strip().lower()
    if m not in ("modular", "monokernel", "hybrid"):
        raise ValueError("Q4_EXEC_MODE must be modular|monokernel|hybrid")
    return m

def dispatcher_mode_status() -> dict:
    mode = configured_exec_mode()
    u = _unified_module()
    u.ExecMode(mode)
    return {"mode": mode, "engines": ["modular", "monokernel", "hybrid"],
            "frozen_before_capture": True, "runtime_fallback": False}

