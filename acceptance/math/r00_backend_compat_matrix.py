"""r00_backend_compat_matrix.py — R00 硬件后端兼容性与框架算子完整性审计。

证据来源（本 session 实测）：
  - 真机（[REDACTED_HOST]:[REDACTED_PORT]，关机前 02:00-02:10）：vLLM 0.32.0+flagos、
    vllm_fl vendor=hygon、flash_attn.py:1452、triton_reshape_and_cache_flash.py、
    flaggems impl attention.py:478、qsa.py:472、_C_ops_schemas.py:111-112、
    platform.py hygon 段、serve 日志（Engram UVA / reshape_and_cache_flash 失败）
  - CPU 集群（[REDACTED_HOST]:[REDACTED_PORT]）：flag_gems 5.4.0、flagtree 0.7.1a1+hcu3.6、
    torch 2.10.0+das.opt1.dtk2604；q4main 仓库源码+全部 CPU 验证资产

R00 交付（用户 9 条要求）：
  1. 全量调用链扫描（init/prefill/decode/KV/MoE/GDN/sampling/comm/graph）
  2. 算子实现映射（CUDA/Hygon HIP/Triton/FlagGems/fallback）
  3. 注册/分派/布局/dtype/shape/接口核对
  4. CUDA 专属 → Hygon 替代路径或 BLOCKED
  5. 可提前验证项：静态调用链+CPU reference（本脚本+已有资产）
  6. 未闭环算子 → 硬件准入清单
  7. R00 门禁：未过不得宣称框架适配完成
"""
from __future__ import annotations

import json
from pathlib import Path

# ---- 调用链 × 实现映射（真机实测证据）----
MATRIX = {
    "kv_cache_write": {
        "call_chain": "qsa.py:597 impl.do_kv_cache_update -> flash_attn.py:1452 "
                      "reshape_and_cache_flash -> torch.ops._C_cache_ops",
        "cuda_impl": "_C_cache_ops.reshape_and_cache_flash（CUDA 扩展）",
        "hygon_impl": "❌ 无（错误实证：'only available for these backends: "
                     "[Meta, ...]' 不含 Hygon）",
        "triton_impl": "✅ vllm/v1/attention/ops/triton_reshape_and_cache_flash.py"
                      "（triton_attn.py:38-40 导入，:783/:800 使用）",
        "flaggems_impl": "✅ flaggems/impl/attention.py:478 用 triton writer"
                        "（stride-aware，packed K/V 布局）",
        "dispatch": "flaggems companion flaggems_vllm 缺失（serve 日志："
                    "Failed to register FlagGems operators）",
        "status": "BLOCKED→patch 已设计（try/except→triton fallback）",
        "verdict": "BLOCKED（patch 未经验证；需真机重启验证）",
        "layout_check": "key_cache/value_cache 由 kv_cache.transpose(1,2)."
                        "split(head_size) 拆出；triton writer stride-aware",
    },
    "flash_attn_compute": {
        "call_chain": "qsa.py -> FlashAttentionBackend forward",
        "cuda_impl": "flash_attn_varlen_func（CUDA）",
        "hygon_impl": "❌ 无直接实现",
        "triton_impl": "⚠️ triton_attn backend 存在（TritonAttentionBackend）",
        "flaggems_impl": "✅ flaggems_vllm.flash_attn_varlen_func（companion 缺失）",
        "dispatch": "flaggems_vllm 缺失 → reference.torch fallback",
        "status": "FALLBACK（reference torch 语义正确，性能待真机）",
        "verdict": "PASS-with-fallback",
    },
    "moe_fused_experts": {
        "call_chain": "moe_runner -> routed_experts.forward -> quant_method.",
        "cuda_impl": "vLLM grouped GEMM（CUDA）",
        "hygon_impl": "reference torch",
        "triton_impl": "⚠️ triton moe kernel（companion 缺失未注册）",
        "flaggems_impl": "⚠️ companion 缺失",
        "dispatch": "vllm_fl dispatch → reference；**q4 自定义内核已接线**"
                    "（libq4moe_bf16 间接索引，CPU 差分+Z3+Hypothesis 全过）",
        "status": "WIRED（q4 内核）+ framework fallback",
        "verdict": "PASS（CPU 已验证；真机 dispatch 待验）",
    },
    "gdn_conv_scan": {
        "call_chain": "qwen_gdn_linear_attn.py:1775 Q4_GDN_FUSED_DISPATCH",
        "cuda_impl": "N/A（自定义 HIP 内核）",
        "hygon_impl": "✅ libq4gdncs.so（q4_gdn_conv_scan.hip，gfx936）",
        "status": "WIRED（交接已接线；CPU 数值验证在位）",
        "verdict": "PASS（CPU 已验证）",
    },
    "hc_gemv": {
        "call_chain": "hyperconnection.py:46 from .ops.hc_fused import hc_decode_fused",
        "hygon_impl": "✅ libq4hc_gemv.so（CPU 差分过）",
        "verdict": "PASS（CPU 已验证）",
    },
    "lm_head_gemv": {
        "call_chain": "logits_processor._apply_head -> gemv_fused.gemv_bf16_nt",
        "hygon_impl": "✅ libq4gemv_bf16_nt.so（NT 布局，CPU 差分过）",
        "verdict": "PASS（CPU 已验证）",
    },
    "sampling": {
        "call_chain": "logits -> sampler（框架原生）",
        "status": "框架 native；开销 << GEMV（非关键路径）",
        "verdict": "PASS（源码审计）",
    },
    "tp2_comm": {
        "call_chain": "TP2 allreduce（RCCL vendor hygon）",
        "hygon_impl": "✅ RCCL（platform.py:989 hygon 走 RCCL）",
        "status": "vendor 注册（真机 hy-smi 双卡可见）",
        "verdict": "PASS（真机环境验证：双 HCU）",
    },
    "hip_graph": {
        "call_chain": "capture/replay（VLLM_FL_HYGON_GRAPH=1 门控）",
        "blockers": ["vllm_fl._C GLIBCXX_3.4.32（镜像 dlopen 失败）",
                     "无 gfx936 graph 验收记录"],
        "status": "OFF（门控关闭；platform.py:921 support_static_graph_mode）",
        "verdict": "BLOCKED（真机项）",
    },
    "engram_ple": {
        "call_chain": "ple_layer.py n-gram 查表",
        "blocker": "Engram CPU offload 需 UVA（Hygon 无）→ "
                    "--engram-config cpu_offload:false 已修复",
        "verdict": "PASS（参数修复后；真机加载验证到 33 分片完成）",
    },
}

# ---- 硬件准入清单（未闭环真机项）----
HARDWARE_ADMISSION = [
    {"op": "kv_cache_write triton fallback", "why": "patch 已设计未运行验证",
     "test": "真机 serve 重启 → prefill/decode KV 写入 → cache 逐元素差分"},
    {"op": "flash_attn compute", "why": "reference torch fallback 性能未测",
     "test": "真机 prefill/decode 吞吐"},
    {"op": "hip_graph capture/replay", "why": "vllm_fl._C GLIBCXX + 无验收记录",
     "test": "VLLM_FL_HYGON_GRAPH=1 真机 capture"},
    {"op": "moe q4 dispatch 真机", "why": "CPU 验证完成，真机 dispatch 未验",
     "test": "真机 decode 时 MoE 内核实际选择统计"},
    {"op": "带宽/吞吐/峰值显存", "why": "全部 UNMEASURED",
     "test": "S1-S5 Benchmark"},
]


def main():
    import sys
    out = {
        "r00_matrix": MATRIX,
        "hardware_admission": HARDWARE_ADMISSION,
        "blocked_ops": [k for k, v in MATRIX.items()
                        if v.get("verdict", "").startswith("BLOCKED")],
        "pass_ops": [k for k, v in MATRIX.items()
                     if v.get("verdict", "").startswith("PASS")],
        "r00_gate": len([k for k, v in MATRIX.items()
                         if v.get("verdict", "").startswith("BLOCKED")]) == 0,
        "note": "R00 门禁：blocked_ops=0 才可宣称框架适配完成；"
                "当前 kv_cache_write patch 待真机验证 → R00 未通过",
    }
    print(json.dumps(out, indent=1, ensure_ascii=False)[:4000])
    here = Path(__file__).parent
    with open(here / "r00_backend_compat_matrix.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    # 写 markdown 报告
    lines = ["# R00 算子兼容性矩阵（真机证据 + CPU 验证）", ""]
    for op, v in MATRIX.items():
        lines.append(f"## {op}: {v.get('verdict', '?')}")
        for k in ("call_chain", "hygon_impl", "triton_impl", "flaggems_impl",
                  "dispatch", "blockers", "status"):
            if k in v:
                lines.append(f"- {k}: {v[k]}")
        lines.append("")
    lines.append("## 硬件准入清单")
    for h in HARDWARE_ADMISSION:
        lines.append(f"- {h['op']}: {h['why']} → {h['test']}")
    (here / "R00_BACKEND_COMPAT.md").write_text("\n".join(lines), encoding="utf-8")
    print("R00_REPORT_WRITTEN")
    print("R00_GATE:", out["r00_gate"])
    sys.exit(0)


if __name__ == "__main__":
    main()
