"""closed_loop_verify.py — #25 闭环纪律验证：最优方案落生产代码证据链。

Pareto 最优设计（pareto_formal 前沿）：
  moe_launches=2（融合间接索引）+ mtp_k=4 + graph_discount=0.6

闭环验证（每项：数学最优 → 生产代码证据 → dispatch 证据）：
  1. moe_launches=2 → libq4moe_bf16.so（间接索引内核）+ venv patch
     （unquantized_fused_moe_method.py forward_native → moe_fused.py）
  2. gemv_nt → libq4gemv_bf16_nt.so + venv patch（logits_processor._apply_head）
  3. graph 可捕获 → q4_custom_ops.py（torch.ops.q4.* custom op 注册）
  4. gdn conv+scan → libq4gdncs.so + venv patch（qwen_gdn_linear_attn）
  5. hc gemv → libq4hc_gemv.so（hyperconnection.py 已接线）
  6. dispatcher 静态计划 → q4_decode_dispatcher.py（每层步骤序列）
  7. mtp_k=4 → R09 控制器（CPU 仿真验证；生产 MTP 路径待真机——如实标注）

验收：最优设计每个组件有生产代码/dispatch 证据；未落地项标 UNMEASURED/待真机。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

REPO = Path("/public/home/ac9nhstknb/q4main")
VENV = Path("/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages")

EVIDENCE = [
    {
        "component": "moe_indirect (moe_launches=2)",
        "math_optimal": "Pareto front: moe_launches=2 p50=189.9",
        "kernel": REPO / "ops/gfx936/lib/q4_moe_bf16_grouped_indirect.hip",
        "lib": REPO / "release/lib_gfx936/libq4moe_bf16.so",
        "venv_patch": VENV / "vllm/model_executor/layers/fused_moe/"
                      "unquantized_fused_moe_method.py",
        "patch_marker": "Q4_MOE_FUSED_DISPATCH",
        "dispatch": "production_overlay/.../q4_decode_dispatcher.py (moe_up_gate)",
    },
    {
        "component": "gemv_nt (lm_head)",
        "math_optimal": "Pareto front: gemv_nt in front designs",
        "kernel": REPO / "ops/gfx936/lib/q4_gemv_bf16_nt.hip",
        "lib": REPO / "release/lib_gfx936/libq4gemv_bf16_nt.so",
        "venv_patch": VENV / "vllm/model_executor/layers/logits_processor.py",
        "patch_marker": "Q4_GEMV_HEAD_DISPATCH",
        "dispatch": "dispatcher (lm_head_gemv)",
    },
    {
        "component": "graph_capturable",
        "math_optimal": "graph_discount=0.6 in Pareto front",
        "kernel": REPO / "production_overlay/vllm/models/qwen4_exp/amd/ops/q4_custom_ops.py",
        "lib": None,
        "venv_patch": VENV / "vllm/models/qwen4_exp/amd/ops/q4_custom_ops.py",
        "patch_marker": "custom_op",
        "dispatch": "torch.ops.q4.* (verified register/discover)",
    },
    {
        "component": "gdn_conv_scan",
        "math_optimal": "CU queue model: gdn 80 launches",
        "kernel": REPO / "ops/gfx936/lib/q4_gdn_conv_scan.hip",
        "lib": REPO / "release/lib_gfx936/libq4gdncs.so",
        "venv_patch": VENV / "vllm/model_executor/layers/mamba/gdn/"
                      "qwen_gdn_linear_attn.py",
        "patch_marker": "Q4_GDN_FUSED_DISPATCH",
        "dispatch": "dispatcher (gdn_conv_scan)",
    },
    {
        "component": "hc_gemv",
        "math_optimal": "dispatcher: hc 160 launches",
        "kernel": REPO / "ops/gfx936/lib/q4_hc_gemv.hip",
        "lib": REPO / "release/lib_gfx936/libq4hc_gemv.so",
        "venv_patch": VENV / "vllm/models/qwen4_exp/amd/hyperconnection.py",
        "patch_marker": "hc_decode_fused",  # via ops/hc_fused.py module
        "dispatch": "dispatcher (hc_mix)",
    },
]


def verify() -> dict:
    rows = []
    for e in EVIDENCE:
        checks = {}
        # 内核源码存在
        checks["kernel_src"] = e["kernel"].exists()
        # 库产物存在
        checks["lib_built"] = (e["lib"].exists() if e["lib"] else "n/a")
        # venv patch 已应用（marker 存在）
        if e["venv_patch"].exists():
            src = e["venv_patch"].read_text(errors="ignore")
            checks["venv_patched"] = e["patch_marker"] in src
        else:
            checks["venv_patched"] = False
        # dispatcher 引用（组件 op 名映射）
        disp = (REPO / "production_overlay/vllm/models/qwen4_exp/amd/ops/"
                "q4_decode_dispatcher.py")
        DISP_OP_MAP = {"moe_indirect": "moe_up_gate", "gemv_nt": "lm_head_gemv",
                       "graph_capturable": "graph_capturable", "gdn_conv_scan": "gdn_conv_scan",
                       "hc_gemv": "hc_mix"}
        op = DISP_OP_MAP.get(e["component"].split()[0].split("(")[0],
                             e["component"].split()[0])
        checks["dispatcher_ref"] = (disp.exists() and op in disp.read_text(errors="ignore"))
        rows.append({"component": e["component"], "checks": checks,
                     "all_evidence": all(v is True or v == "n/a"
                                      for v in checks.values())})
    out = {
        "optimal_design": {"moe_launches": 2, "gemv_nt": True,
                           "graph_discount": 0.6, "mtp_k": 4},
        "components": rows,
        "mtp_production_note": "mtp_k=4: R09 controller CPU-verified; "
                               "production MTP path (KV/GDN/PLE rollback) "
                               "requires real machine",
        "closed_loop_ok": all(r["all_evidence"] for r in rows),
    }
    return out


def main():
    import sys
    out = verify()
    print(json.dumps(out, indent=1))
    here = Path(__file__).parent
    with open(here / "closed_loop_verify.json", "w") as f:
        json.dump(out, f, indent=1)
    print("CLOSED_LOOP_OK:", out["closed_loop_ok"])
    sys.exit(0 if out["closed_loop_ok"] else 1)


if __name__ == "__main__":
    main()
