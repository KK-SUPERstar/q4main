"""HC gate-mix 形状守卫回归（覆盖 mix / combine_and_mix 两条路径）。

r8 真机缺陷：`_hc_gate_mix_kernel` 按 `stream*HC_DIM + offs` 读到
`[0, HC*HC_DIM)`，但 `mix()` 传入的 x 可能是未复制的 `[M, HC_DIM]`，
末行越界触发 VMFault。修复要求：形状不满足 kernel 前提必须回退 PyTorch，
禁止继续调用融合核。
"""
from __future__ import annotations

import importlib.util
import os

import numpy as np
import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GUARD = os.path.join(
    REPO, "production_overlay/vllm/models/qwen4_exp/amd/ops/hc_guard.py"
)
HYPER = os.path.join(
    REPO, "production_overlay/vllm/models/qwen4_exp/amd/hyperconnection.py"
)

HIDDEN = 2048
HC = 4
HC_DIM = HIDDEN  # hyper_hidden_size // HC = 8192 // 4


def _load_guard():
    spec = importlib.util.spec_from_file_location("q4_hc_guard_under_test", GUARD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mix_path_narrow_x_falls_back():
    """mix(): x=[M, 2048]（未复制）、gate=[M, 8192] → REF，禁止进 kernel。"""
    g = _load_guard()
    assert g.gate_mix_plan((512, HIDDEN), 1, (512, HC * HC_DIM), 1, HC) == g.REF


def test_combine_and_mix_path_full_width_uses_fused():
    """combine_and_mix(): x=[M, 8192]、gate=[M, 8192] → FUSED。"""
    g = _load_guard()
    assert g.gate_mix_plan((512, HC * HC_DIM), 1, (512, HC * HC_DIM), 1, HC) == g.FUSED


def test_non_contiguous_inner_stride_falls_back():
    g = _load_guard()
    assert g.gate_mix_plan((8, HC * HC_DIM), 2, (8, HC * HC_DIM), 1, HC) == g.REF
    assert g.gate_mix_plan((8, HC * HC_DIM), 1, (8, HC * HC_DIM), 2, HC) == g.REF


def test_row_mismatch_rejected():
    g = _load_guard()
    assert g.gate_mix_plan((8, HIDDEN), 1, (7, HC * HC_DIM), 1, HC) == g.REJECT


def test_illegal_width_rejected():
    """既不是 HC_DIM 也不是 HC*HC_DIM，没有可定义的数学语义。"""
    g = _load_guard()
    assert g.gate_mix_plan((8, 4096), 1, (8, HC * HC_DIM), 1, HC) == g.REJECT
    assert g.gate_mix_plan((8, HIDDEN), 1, (8, HC * HC_DIM + 1), 1, HC) == g.REJECT
    assert g.gate_mix_plan((8, HIDDEN), 1, (8, HC * HC_DIM), 1, 0) == g.REJECT


def test_both_call_sites_guarded():
    """mix 与 combine_and_mix 都必须经过守护入口，不得直连 op。"""
    src = open(HYPER, encoding="utf-8").read()
    assert src.count("block_input = _hc_gate_mix_guarded(xn, gate, self.hc_count)") == 2
    assert "block_input = hc_gate_mix(xn, gate, self.hc_count)" not in src


def _ref_numpy(x: np.ndarray, gate: np.ndarray, hc: int) -> np.ndarray:
    n, dim = gate.shape
    hc_dim = dim // hc
    if x.shape[1] == hc_dim:
        x = np.tile(x, (1, hc))
    g = gate.reshape(n, hc, hc_dim)
    xx = x.reshape(n, hc, hc_dim)
    return ((1.0 / (1.0 + np.exp(-g))) * xx).mean(axis=1)


def test_reference_formula_expand_semantics():
    """回退语义：窄 x 复制后按 (1/HC)Σσ(g)·x 求值，与逐元素暴力实现一致。"""
    rng = np.random.default_rng(7)
    n, hc, hc_dim = 3, HC, HC_DIM
    x = rng.standard_normal((n, hc_dim)).astype(np.float32)
    gate = rng.standard_normal((n, hc * hc_dim)).astype(np.float32)

    fast = _ref_numpy(x, gate, hc)

    brute = np.zeros((n, hc_dim), dtype=np.float32)
    for i in range(n):
        for j in range(hc_dim):
            acc = 0.0
            for s in range(hc):
                gj = gate[i, s * hc_dim + j]
                xj = x[i, j]
                acc += (1.0 / (1.0 + np.exp(-gj))) * xj
            brute[i, j] = acc / hc

    assert np.allclose(fast, brute, atol=1e-5), float(np.abs(fast - brute).max())
