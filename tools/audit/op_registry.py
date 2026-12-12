"""op_registry — 自研算子/优化成果全量台账（六级证据矩阵的唯一数据源）。

每条记录字段：
  name       算子/成果名
  kind       kernel | python | config
  src        源文件（相对仓库）
  src_syms   源码中必须出现的符号/标记
  so         生产库（release/lib_gfx936/），无则 None
  so_syms    库中必须导出的符号（读取 nm -D）
  wired_file 安装态接线文件（site-packages 相对）
  wired_marks 接线必须出现的标记
  test       数值/回归测试（仓库相对）
  tier       ACTIVE | UNWIRED | SUPERSEDED | ARCH_LEGACY | CONFIG
  basis      判定依据（SUPERSEDED/UNWIRED/ARCH_LEGACY 必填）
"""
from __future__ import annotations

OPS = [
    # ---------------- gfx936 生产内核（ACTIVE） ----------------
    dict(name="gdn_conv_scan", kind="kernel",
         src="ops/gfx936/lib/q4_gdn_conv_scan.hip",
         src_syms=["q4_gdn_conv_scan_bb", "q4_gdn_conv_scan_bf", "q4_gdn_conv_scan_ff"],
         so="libq4gdncs.so", so_syms=["q4_gdn_conv_scan_bb", "q4_gdn_conv_scan_bf"],
         wired_file="vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
         wired_marks=["Q4_GDN_FUSED_DISPATCH"],
         test="tests/install/test_moe_shared_math.py", tier="ACTIVE", basis=""),
    dict(name="moe_monolithic", kind="kernel",
         src="ops/gfx936/lib/q4_moe_bf16_grouped_indirect.hip",
         src_syms=["q4_moe_grouped_bf16_indirect", "q4_moe_down_swiglu_h"],
         so="libq4moe_bf16.so", so_syms=["q4_moe_grouped_bf16_indirect", "q4_moe_down_swiglu_h"],
         wired_file="vllm/model_executor/layers/fused_moe/unquantized_fused_moe_method.py",
         wired_marks=["Q4_MOE_MONO_DISPATCH"],
         test="tests/install/test_monolithic.py", tier="ACTIVE", basis=""),
    dict(name="head_gemv_nt", kind="kernel",
         src="ops/gfx936/lib/q4_gemv_bf16_nt.hip", src_syms=["q4_gemv_bf16_nt"],
         so="libq4gemv_bf16_nt.so", so_syms=["q4_gemv_bf16_nt"],
         wired_file="vllm/model_executor/layers/logits_processor.py",
         wired_marks=["Q4_GEMV_HEAD_DISPATCH"],
         test="tests/install/test_abi_preflight.py", tier="ACTIVE", basis=""),
    dict(name="hc_mix", kind="kernel",
         src="ops/gfx936/lib/q4_hc_gemv.hip",
         src_syms=["q4_hc_up_gate_mix", "q4_hc_gemv_down_silu"],
         so="libq4hc_gemv.so", so_syms=["q4_hc_up_gate_mix", "q4_hc_gemv_down_silu"],
         wired_file="vllm/models/qwen4_exp/amd/hyperconnection.py",
         wired_marks=["hc_decode_fused"],
         test="tests/install/test_abi_preflight.py", tier="ACTIVE", basis=""),
    # ---------------- 已构建但无生产调用点（UNWIRED，须显式登记） ----------------
    dict(name="gdn_decode_fused", kind="kernel",
         src="ops/gfx936/lib/q4gdn_fused_api.hip",
         src_syms=["q4_gdn_decode_a", "q4_gdn_decode_b", "q4_gdn_decode_c"],
         so="libq4gdn_fused.so", so_syms=["q4_gdn_decode_a", "q4_gdn_decode_c"],
         wired_file="vllm/models/qwen4_exp/amd/ops/gdn_fused.py", wired_marks=[],
         test="", tier="UNWIRED",
         basis="decode_a/b/c 为独立 decode 核；生产 decode 走 conv_scan 融合 + 框架 ssm，无调用点"),
    # ---------------- 被取代（SUPERSEDED，带技术依据） ----------------
    dict(name="gdn_fp32_legacy", kind="kernel", src="ops/gfx906/src/lib/q4gdn_api.hip",
         src_syms=["q4_gdn_conv1d", "q4_gdn_decode"], so="libq4gdn.so",
         so_syms=["q4_gdn_conv1d", "q4_gdn_decode"], wired_file="", wired_marks=[], test="",
         tier="SUPERSEDED", basis="FP32 conv1d/decode 分离实现，已被 conv+scan 融合核 libq4gdncs（b/f 双精度组合）取代"),
    dict(name="gemv_fp16_legacy", kind="kernel", src="ops/gfx906/src/lib/q4gemv_api.hip",
         src_syms=["q4_gemv_f16"], so="libq4gemv.so", so_syms=["q4_gemv_f16"],
         wired_file="", wired_marks=[], test="",
         tier="SUPERSEDED", basis="FP16 GEMV，生产走 BF16 NT 布局核 libq4gemv_bf16_nt（lm_head 需 BF16 输出）"),
    dict(name="moe_fp16_legacy", kind="kernel", src="ops/gfx906/src/lib/q4moe_api.hip",
         src_syms=["q4_moe_fused"], so="libq4moe.so", so_syms=["q4_moe_fused"],
         wired_file="", wired_marks=[], test="",
         tier="SUPERSEDED", basis="FP16 融合 MoE，生产走 BF16 grouped/indirect + down_swiglu_h"),
    # ---------------- Python 侧生产模块 ----------------
    dict(name="decode_dispatcher", kind="python",
         src="production_overlay/vllm/models/qwen4_exp/amd/ops/q4_decode_dispatcher.py",
         src_syms=["static_plan", "verify_plan"], so=None, so_syms=[],
         wired_file="vllm/models/qwen4_exp/amd/model.py",
         wired_marks=["Q4_DISPATCHER_BOOT_CHECK"],
         test="tests/install/test_dispatcher_real_call.py", tier="ACTIVE", basis=""),
    dict(name="moe_shared", kind="python",
         src="production_overlay/vllm/models/qwen4_exp/amd/ops/moe_shared.py",
         src_syms=["moe_monolithic_attempt", "compute_shared_sync", "combine_shared_routed"],
         so=None, so_syms=[], wired_file="vllm/model_executor/layers/fused_moe/unquantized_fused_moe_method.py",
         wired_marks=["Q4_MOE_SHARED_COMPAT"], test="tests/install/test_moe_shared_math.py",
         tier="ACTIVE", basis=""),
    dict(name="lib_resolver", kind="python",
         src="production_overlay/vllm/models/qwen4_exp/amd/ops/_libresolve.py",
         src_syms=["candidates", "native_lib_resolution"], so=None, so_syms=[],
         wired_file="vllm/models/qwen4_exp/amd/ops/moe_fused.py",
         wired_marks=["_libresolve"], test="tests/install/test_libresolve.py", tier="ACTIVE", basis=""),
    dict(name="custom_ops_dispatch", kind="python",
         src="production_overlay/vllm/models/qwen4_exp/amd/ops/q4_custom_ops.py",
         src_syms=["q4_moe_bf16_decode_op", "q4_gemv_bf16_nt_op"], so=None, so_syms=[],
         wired_file="vllm/model_executor/layers/logits_processor.py",
         wired_marks=["q4_custom_ops"], test="tests/install/test_dispatcher_real_call.py",
         tier="ACTIVE", basis=""),
    # ---------------- 架构遗留（gfx906 研究，不属 gfx936 生产） ----------------
    dict(name="gfx906_research_kernels", kind="kernel",
         src="ops/gfx906/src/qsa/qsa_ops.hip", src_syms=["qsa"], so=None, so_syms=[],
         wired_file="", wired_marks=[], test="", tier="ARCH_LEGACY",
         basis="gfx906 wave64 研究线（QSA/PLE/MTP/engram/router/fuse/gemm），release/lib_gfx936 无对应产物；"
               "gfx936 生产未使用（ops/STATUS.md 记为研究结论，非生产件）"),
]
