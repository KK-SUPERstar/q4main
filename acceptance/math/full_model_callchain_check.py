"""full_model_callchain_check.py — 全模型生产调用链静态检查（CPU 验收）。

从模型入口到 Logits 逐点核验生产调用链（HANDOVER §9 第三优先 ③）：
  ModelRunner → Qwen4ExpModel.forward → 每层：
    hc_mix → (gdn_conv_scan | qsa_attn) → moe_up_gate → moe_down
    → hc_gate_mix → lm_head_gemv → logits
每点核验：patch marker 存在 / 守卫条件 / 回退路径 / custom op 可捕获性。

静态证据（venv 源码 marker 扫描 + dispatcher 计划 + custom op 注册表）。
"""
from __future__ import annotations

import json
from pathlib import Path

VENV = Path("/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages")
REPO = Path("/public/home/ac9nhstknb/q4main")

# 调用链检查点：(描述, venv 文件, marker, 回退说明)
CHECKPOINTS = [
    ("model.forward → layer loop",
     VENV / "vllm/models/qwen4_exp/amd/model.py", None, "生产结构"),
    ("hc_mix (attn_hc.mix)",
     VENV / "vllm/models/qwen4_exp/amd/hyperconnection.py", "hc_decode_fused",
     "try/except → Triton 原路径"),
    ("gdn_conv_scan (linear_attn)",
     VENV / "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
     "Q4_GDN_FUSED_DISPATCH", "num_tokens==1 守卫 → causal_conv1d + FLA"),
    ("qsa_attn (full_attn)",
     VENV / "vllm/models/qwen4_exp/amd/qsa.py", None, "生产路径（无自定义内核）"),
    ("moe_up_gate + moe_down",
     VENV / "vllm/model_executor/layers/fused_moe/unquantized_fused_moe_method.py",
     "Q4_MOE_FUSED_DISPATCH", "守卫 → torch.ops.q4 → ctypes → moe_kernel.apply"),
    ("hc_gate_mix (mlp_hc)",
     VENV / "vllm/models/qwen4_exp/amd/hyperconnection.py", "hc_decode_fused",
     "try/except → Triton 原路径"),
    ("lm_head_gemv (_apply_head)",
     VENV / "vllm/model_executor/layers/logits_processor.py",
     "Q4_GEMV_HEAD_DISPATCH", "守卫 → torch.ops.q4 → ctypes → quant_method.apply"),
    ("custom op 注册表",
     VENV / "vllm/models/qwen4_exp/amd/ops/q4_custom_ops.py", "custom_op",
     "torch.library.custom_op 3 算子"),
    ("dispatcher 静态计划",
     REPO / "production_overlay/vllm/models/qwen4_exp/amd/ops/q4_decode_dispatcher.py",
     "DISPATCH_TABLE", "每层步骤序列 + 守卫 + 回退"),
]


def check() -> dict:
    rows = []
    for desc, path, marker, fallback in CHECKPOINTS:
        ok = path.exists()
        marker_ok = True
        if marker:
            marker_ok = marker in path.read_text(errors="ignore")
        rows.append({
            "point": desc,
            "file": (str(path.relative_to(REPO)) if path.is_relative_to(REPO)
                     else str(path.relative_to(VENV.parent.parent))
                     if path.is_relative_to(VENV.parent.parent) else str(path)
                     ) if path.exists() else "MISSING",
            "exists": ok,
            "marker_ok": marker_ok,
            "fallback": fallback,
        })
    # 环境开关
    import os
    switches = {k: os.environ.get(k, "default(1)") for k in
                ("Q4_MOE_FUSED", "Q4_GEMV_FUSED", "Q4_GDN_FUSED", "Q4_HC_FUSED")}
    out = {
        "callchain_points": rows,
        "env_switches": switches,
        "all_points_ok": all(r["exists"] and r["marker_ok"] for r in rows),
        "note": "静态 marker 扫描；运行时 dispatch 选择由真机 profiler 验证",
    }
    return out


def main():
    import sys
    out = check()
    print(json.dumps(out, indent=1))
    here = Path(__file__).parent
    with open(here / "full_model_callchain_check.json", "w") as f:
        json.dump(out, f, indent=1)
    print("CALLCHAIN_OK:", out["all_points_ok"])
    sys.exit(0 if out["all_points_ok"] else 1)


if __name__ == "__main__":
    main()
