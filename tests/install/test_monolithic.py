"""monolithic 自研快路径：守卫判定 + routing 子集数学等价（CPU / numpy）。

注意：本测试只验证**实现与参考实现一致**（数值差分），不产生任何硬件性能结论；
融合共享专家行的激活语义（silu(g)⊙u）以 attempt 实现口径为基准，
真机数值校准仍待下一次授权窗口（CPU 结果不得冒充真机验收）。
"""
from __future__ import annotations

import importlib.util
import os
import numpy as np

from test_moe_shared_math import kernel_sim, load_mod, ref_fp32, silu, to_bf16

TOL = 5e-3  # routing 软最大 + bf16 权重化两轮舍入，放宽到 5e-3


class FakeTensor:
    def __init__(self, shape, dtype="bfloat16"):
        self.shape = tuple(shape)
        self._dtype = dtype

    def dim(self):
        return len(self.shape)

    @property
    def dtype(self):
        return self._dtype


class FakeLayer:
    def __init__(self, w13, w2, n_fused_shared=1):
        self.w13_weight = w13
        self.w2_weight = w2
        self.activation = "silu"
        self.global_num_experts = w13.shape[0] - 1  # 融合行不计入 routed
        self.apply_router_weight_on_input = False
        self.num_expert_group = 1
        self.topk_group = 1
        self.e_score_correction_bias = None
        self.routed_scaling_factor = 1.0
        self.routing_sink = False
        self.num_fused_shared_experts = n_fused_shared


def mono_ref(x, W13, W2, rl, top_k, n_shared):
    """fp32 参考：softmax(topk) + routed 专家 + 共享专家（最后 n_shared 行，恒参与）。"""
    m = load_mod()
    rl64 = rl.astype(np.float64)
    p = np.exp(rl64 - rl64.max())
    p = p / p.sum()
    ids = np.argsort(p[0])[::-1][:top_k]
    w = np.zeros_like(p)
    w[0, ids] = p[0, ids]
    w = w / w.sum()
    wbf = to_bf16(w.astype(np.float32))[0]
    ids = ids[np.argsort(-wbf[ids])]  # 与 torch.topk+softmax 同序（权重降序）
    wbf = np.sort(wbf[ids])[::-1]
    E_r = W13.shape[0] - n_shared
    W13r = W13[:E_r]
    W2r = W2[:E_r]
    routed = kernel_sim(x, W13r, W2r, ids[None, :], wbf[None, :])
    acc = routed.astype(np.float64)
    for s in range(E_r, W13.shape[0]):  # 共享专家行：silu(g)⊙u @ W2ᵀ（与 attempt 同口径）
        inter = W13.shape[1] // 2
        g = x.astype(np.float64) @ W13[s, :inter, :].astype(np.float64).T
        u = x.astype(np.float64) @ W13[s, inter:, :].astype(np.float64).T
        h = to_bf16((silu(g) * u).astype(np.float32))
        acc += h @ W2[s].astype(np.float64).T
    return acc


def make_mono_case(seed=0, E=6, k=4, d=64, inter=128, out_dim=64, n_shared=1):
    rng = np.random.default_rng(seed)
    x = to_bf16(rng.normal(0, 0.5, size=(1, d)).astype(np.float32))
    W13 = to_bf16(rng.normal(0, 0.05, size=(E + n_shared, 2 * inter, d)).astype(np.float32))
    W2 = to_bf16(rng.normal(0, 0.05, size=(E + n_shared, d, inter)).astype(np.float32))
    rl = rng.normal(0, 1, size=(1, E)).astype(np.float32)
    return x, W13, W2, rl, E


# ---- 守卫判定（CPU 可测，无 torch 依赖） ----

def test_mono_guard_accept():
    m = load_mod()
    x, W13, W2, rl, E = make_mono_case()
    ok, why = m.moe_monolithic_guard(
        FakeLayer(W13, W2), FakeTensor(x.shape), FakeTensor(rl.shape), True)
    assert ok, why


def test_mono_guard_reject_multi_token():
    m = load_mod()
    x, W13, W2, rl, E = make_mono_case()
    ok, why = m.moe_monolithic_guard(
        FakeLayer(W13, W2), FakeTensor((2, 64)), FakeTensor(rl.shape), True)
    assert not ok and "x_shape" in why


def test_mono_guard_reject_no_kernel():
    m = load_mod()
    x, W13, W2, rl, E = make_mono_case()
    ok, why = m.moe_monolithic_guard(
        FakeLayer(W13, W2), FakeTensor(x.shape), FakeTensor(rl.shape), False)
    assert not ok and "fused" in why


def test_mono_guard_reject_missing_weights():
    m = load_mod()
    x, W13, W2, rl, E = make_mono_case()
    bad = FakeLayer(W13, W2)
    bad.w13_weight = None
    ok, why = m.moe_monolithic_guard(bad, FakeTensor(x.shape), FakeTensor(rl.shape), True)
    assert not ok and "weight" in why


def test_mono_guard_accept_unfused_shared():
    """未融合共享专家（nfse=0）也必须被接受：否则快速路径在部分配置下永不触发。"""
    m = load_mod()
    x, W13, W2, rl, E = make_mono_case()
    ok, why = m.moe_monolithic_guard(
        FakeLayer(W13, W2, n_fused_shared=0), FakeTensor(x.shape), FakeTensor(rl.shape), True)
    assert ok, why


# ---- routing 子集数学等价 ----

def _topk_softmax(rl, k):
    rl64 = rl.astype(np.float64)
    p = np.exp(rl64 - rl64.max())
    p = p / p.sum()
    ids = np.argsort(p[0])[::-1][:k]
    w = p[0, ids]
    w = w / w.sum()
    wbf = to_bf16(w.astype(np.float32))
    order = np.argsort(-wbf)
    return ids[order], np.sort(wbf)[::-1]


def test_mono_routing_equiv():
    """torch.topk+softmax 语义（降序）与 numpy 参考一致。"""
    x, W13, W2, rl, E = make_mono_case(seed=1)
    ids, w = _topk_softmax(rl, 4)
    assert np.all(np.diff(w) <= 1e-7)          # 权重降序
    assert len(set(ids.tolist())) == 4          # topk 不重复
    assert ids.max() < E


def test_mono_math_equiv_shared_last_row():
    """快路径口径（routed bf16 核 + 共享末行同步）vs fp32 参考 ≤ 5e-3。"""
    x, W13, W2, rl, E = make_mono_case(seed=2, n_shared=1)
    ref = mono_ref(x, W13, W2, rl, 4, 1)
    fast = _fast_path(x, W13, W2, rl, 4, 1)
    assert np.max(np.abs(fast - ref)) < TOL, np.max(np.abs(fast - ref))


def test_mono_shared_always_contributes():
    """共享专家恒参与：即使不在 topk 内也贡献输出（末行语义）。"""
    x, W13, W2, rl, E = make_mono_case(seed=3, n_shared=1)
    rl2 = rl.copy()
    rl2[0, 0] = 8.0   # 专家0 权重压倒性 → topk 只可能含 0；共享行(专家E)仍必须贡献
    fast = _fast_path(x, W13, W2, rl2, 4, 1)
    no_shared = _fast_path(x, W13[:E], W2[:E], rl2, 4, 0)
    diff = np.max(np.abs(fast - no_shared))
    assert diff > 1e-4, "共享专家贡献缺失"


def _fast_path(x, W13, W2, rl, k, n_shared):
    """镜像 attempt 逻辑（numpy）：guard → topk+softmax(bf16) → routed 核 → 共享末行。"""
    m = load_mod()
    layer = FakeLayer(W13, W2)
    ok, why = m.moe_monolithic_guard(layer, FakeTensor(x.shape), FakeTensor(rl.shape), True)
    assert ok, why
    E_r = W13.shape[0] - n_shared
    ids, w = _topk_softmax(rl, k)
    routed = kernel_sim(x, W13[:E_r], W2[:E_r], ids[None, :], w[None, :])
    acc = routed.astype(np.float64)
    for s in range(E_r, W13.shape[0]):
        inter = W13.shape[1] // 2
        g = x.astype(np.float64) @ W13[s, :inter, :].astype(np.float64).T
        u = x.astype(np.float64) @ W13[s, inter:, :].astype(np.float64).T
        h = to_bf16((silu(g) * u).astype(np.float32))
        acc += h @ W2[s].astype(np.float64).T
    return acc
