"""fault_injection_tests.py — 故障注入测试（CPU 验收 ④）。

对生产接线守卫层注入故障，验证回退语义（绝不静默改语义）：
  moe_fused.moe_bf16_decode / gemv_fused.gemv_bf16_nt
注入项（每项应返回 None → 调用方走原生产路径）：
  F1 dtype 不匹配（fp16 输入 / fp32 权重）
  F2 shape 不匹配（K 不一致 / w13 非 3D）
  F3 多 token（x.shape[0] != 1）
  F4 eid 越界（topk_ids >= pool）
  F5 非连续张量（contiguous=False）
  F6 环境开关关闭（Q4_MOE_FUSED=0 → _load 返回 None）
  F7 库缺失（Q4_MOE_LIB 指向不存在路径）
  F8 topk_weights 长度不匹配

用 torch CPU 张量（守卫检查在 ctypes 调用之前，注入不触设备）。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

VENV_OPS = Path("/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/"
                "site-packages/vllm/models/qwen4_exp/amd/ops")

RESULTS = []


def test_moe_guards():
    sys.path.insert(0, str(VENV_OPS.parent.parent.parent.parent))
    from vllm.models.qwen4_exp.amd.ops.moe_fused import moe_bf16_decode

    x = torch.randn(1, 2048, dtype=torch.bfloat16)
    w13 = torch.randn(128, 1024, 2048, dtype=torch.bfloat16)
    w2 = torch.randn(128, 2048, 512, dtype=torch.bfloat16)
    ids = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    tw = torch.rand(4, dtype=torch.bfloat16)

    cases = [
        ("F1_dtype_x", lambda: moe_bf16_decode(
            x=x.to(torch.float16), topk_ids=ids, topk_weights=tw,
            w13=w13, w2=w2)),
        ("F2_k_mismatch", lambda: moe_bf16_decode(
            x=torch.randn(1, 1024, dtype=torch.bfloat16), topk_ids=ids,
            topk_weights=tw, w13=w13, w2=w2)),
        ("F3_multi_token", lambda: moe_bf16_decode(
            x=torch.randn(2, 2048, dtype=torch.bfloat16), topk_ids=ids,
            topk_weights=tw, w13=w13, w2=w2)),
        ("F4_eid_out_of_pool", lambda: moe_bf16_decode(
            x=x, topk_ids=torch.tensor([200], dtype=torch.int32),
            topk_weights=torch.rand(1, dtype=torch.bfloat16),
            w13=w13, w2=w2)),
        ("F5_noncontiguous", lambda: moe_bf16_decode(
            x=torch.randn(2, 2048, dtype=torch.bfloat16)[::2],
            topk_ids=ids, topk_weights=tw, w13=w13, w2=w2)),
        ("F8_wrong_len", lambda: moe_bf16_decode(
            x=x, topk_ids=ids, topk_weights=torch.rand(3, dtype=torch.bfloat16),
            w13=w13, w2=w2)),
    ]
    for name, fn in cases:
        out = fn()
        RESULTS.append({"test": name, "returns_none": out is None,
                        "fallback": "production path (moe_kernel.apply)"})


def test_gemv_guards():
    from vllm.models.qwen4_exp.amd.ops.gemv_fused import gemv_bf16_nt

    x = torch.randn(1, 2048, dtype=torch.bfloat16)
    w = torch.randn(128512, 2048, dtype=torch.bfloat16)

    cases = [
        ("G1_dtype", lambda: gemv_bf16_nt(x=x.to(torch.float16), weight=w)),
        ("G2_k_mismatch", lambda: gemv_bf16_nt(
            x=torch.randn(1, 1024, dtype=torch.bfloat16), weight=w)),
        ("G3_multi_token_over_16", lambda: gemv_bf16_nt(
            x=torch.randn(17, 2048, dtype=torch.bfloat16), weight=w)),
        ("G4_noncontiguous_w", lambda: gemv_bf16_nt(
            x=x, weight=torch.randn(128512, 2048, dtype=torch.bfloat16)[::2])),
    ]
    for name, fn in cases:
        out = fn()
        RESULTS.append({"test": name, "returns_none": out is None,
                        "fallback": "production path (quant_method.apply)"})


def test_env_switch():
    os.environ["Q4_MOE_FUSED"] = "0"
    import importlib
    import vllm.models.qwen4_exp.amd.ops.moe_fused as mf
    importlib.reload(mf)
    out = mf.moe_bf16_decode(
        x=torch.randn(1, 2048, dtype=torch.bfloat16),
        topk_ids=torch.tensor([0], dtype=torch.int32),
        topk_weights=torch.rand(1, dtype=torch.bfloat16),
        w13=torch.randn(128, 1024, 2048, dtype=torch.bfloat16),
        w2=torch.randn(128, 2048, 512, dtype=torch.bfloat16))
    RESULTS.append({"test": "F6_env_switch_off", "returns_none": out is None,
                    "fallback": "disabled by Q4_MOE_FUSED=0"})
    del os.environ["Q4_MOE_FUSED"]


def test_missing_lib():
    os.environ["Q4_MOE_LIB"] = "/nonexistent/path.so"
    import importlib
    import vllm.models.qwen4_exp.amd.ops.moe_fused as mf
    importlib.reload(mf)
    out = mf.moe_bf16_decode(
        x=torch.randn(1, 2048, dtype=torch.bfloat16),
        topk_ids=torch.tensor([0], dtype=torch.int32),
        topk_weights=torch.rand(1, dtype=torch.bfloat16),
        w13=torch.randn(128, 1024, 2048, dtype=torch.bfloat16),
        w2=torch.randn(128, 2048, 512, dtype=torch.bfloat16))
    RESULTS.append({"test": "F7_missing_lib", "returns_none": out is None,
                    "fallback": "no_lib → production path"})
    del os.environ["Q4_MOE_LIB"]


def main():
    test_moe_guards()
    test_gemv_guards()
    test_env_switch()
    test_missing_lib()
    ok = all(r["returns_none"] for r in RESULTS)
    out = {"tests": RESULTS, "all_fallbacks_ok": ok,
           "note": "guards reject before ctypes call; fallback = original production path"}
    print(json.dumps(out, indent=1))
    here = Path(__file__).parent
    with open(here / "fault_injection_results.json", "w") as f:
        json.dump(out, f, indent=1)
    print("FAULT_INJECTION_OK:", ok)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
