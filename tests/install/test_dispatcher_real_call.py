"""生产 Dispatcher 真实函数调用测试（非 Mock、非独立模块复刻）。

要点：直接加载安装态/overlay 里的 `q4_decode_dispatcher.py` 源文件，调用其
真实函数 `static_plan()` / `verify_plan()`，断言返回结构与 DISPATCH_TABLE 一致。
"""
from __future__ import annotations

import importlib.util
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CANDIDATES = [
    os.path.join(REPO, "production_overlay/vllm/models/qwen4_exp/amd/ops/q4_decode_dispatcher.py"),
    "/public/home/scnlt6gwid/qwen4_vllm/venv310/lib/python3.10/site-packages/"
    "vllm/models/qwen4_exp/amd/ops/q4_decode_dispatcher.py",
]


def load_dispatcher():
    path = next((p for p in CANDIDATES if os.path.exists(p)), None)
    assert path, "找不到 q4_decode_dispatcher.py"
    spec = importlib.util.spec_from_file_location("q4_decode_dispatcher_under_test", path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def test_static_plan_real_call():
    m = load_dispatcher()
    plan = m.static_plan("gdn", 1)
    assert isinstance(plan, dict) and plan, "static_plan 必须返回非空计划"
    plan2 = m.static_plan("qsa", 1)
    assert isinstance(plan2, dict)


def test_verify_plan_real_call_consistency():
    """真实调用 verify_plan()，校验计划自洽（本轮真机缺陷回归：Dispatcher 曾是死代码）。"""
    m = load_dispatcher()
    rep = m.verify_plan()
    assert isinstance(rep, dict)
    assert rep.get("plan_ok") is True, rep
    assert not rep.get("errors"), rep
    table = m.DISPATCH_TABLE
    for layer in ("hc_mix", "gdn_conv_scan", "moe_up_gate", "moe_down", "lm_head_gemv"):
        assert layer in table, f"DISPATCH_TABLE 缺少 {layer}"
        assert table[layer].get("symbol") and table[layer].get("fallback")


def test_launch_census_arithmetic():
    """census 自洽：raw - fusion_saved == post_fusion，且 full_wired_target ≤ post_fusion。"""
    m = load_dispatcher()
    c = m.LAUNCH_CENSUS
    assert c["raw_per_step"] - c["fusion_saved"] == c["post_fusion"]
    assert c["full_wired_target"] <= c["post_fusion"]


def test_runtime_allowed_real_call():
    """R01 运行时决策出口：真实调用 switch_enabled/runtime_allowed（非 Mock）。"""
    m = load_dispatcher()
    # 默认环境开关开
    for op in ("hc_mix", "gdn_conv_scan", "moe_up_gate", "moe_down", "lm_head_gemv"):
        assert m.switch_enabled(op) is True, op
    # Switch state alone cannot activate kernels excluded by the production path.
    for op in ("moe_up_gate", "moe_down", "gdn_conv_scan"):
        for batch in (1, 8):
            assert m.runtime_allowed(op, batch) == (False, "production_path")
    assert m.runtime_allowed("lm_head_gemv", 1) == (True, "decode_fast_path")
    assert m.runtime_allowed("lm_head_gemv", 8) == (False, "prefill_or_multi_token")
    for layer, included, excluded in (
        ("linear_attention", "gdn_conv_scan", "qsa_attention"),
        ("full_attention", "qsa_attention", "gdn_conv_scan"),
    ):
        ops = {v["op"] for v in m.static_plan(layer, 1)["steps"]}
        assert included in ops and excluded not in ops
    # 生产路径算子（QSA）不进快路径
    ok, reason = m.runtime_allowed("qsa_attention", 1)
    assert ok is False and reason == "production_path", (ok, reason)
    # 未知 op
    ok, reason = m.runtime_allowed("nope", 1)
    assert ok is False and reason == "unknown_op", (ok, reason)
