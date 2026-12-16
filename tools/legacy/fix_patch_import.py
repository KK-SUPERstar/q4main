#!/usr/bin/env python3
"""fix_patch_import.py — 修正 patch_moe_fused.py 的 import 路径（一次性工具）。"""
p = "/public/home/scnlt6gwid/q4main/tools/patch_moe_fused.py"
src = open(p, encoding="utf-8").read()
src = src.replace(
    "from vllm_fl.ops.fused_moe.moe_fused import moe_bf16_decode",
    "from vllm.models.qwen4_exp.amd.ops.moe_fused import moe_bf16_decode",
)
open(p, "w", encoding="utf-8").write(src)
print("fixed:", "vllm.models.qwen4_exp" in src)
assert "vllm_fl.ops.fused_moe.moe_fused" not in src
print("OK")
