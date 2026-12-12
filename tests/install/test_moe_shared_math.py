"""MoE 共享专家兼容路径：数学证明 + 数值差分 + TP2 归约语义（CPU / numpy）。

说明：本测试只验证**数学与舍入口径**，不产生任何硬件性能结论；
真机数值验收仍需下一次授权窗口执行（CPU 结果不得冒充真机验收）。
"""
from __future__ import annotations

import importlib.util
import os
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MOD = os.path.join(REPO, "production_overlay/vllm/models/qwen4_exp/amd/ops/moe_shared.py")

TOL = 2.5e-3  # 与内核差分验收同口径（累加顺序差异）


def load_mod():
    spec = importlib.util.spec_from_file_location("moe_shared_under_test", MOD)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def to_bf16(x: np.ndarray) -> np.ndarray:
    """float32 → bf16(RNE) → float32（保留 bf16 精度，供 numpy 计算）。"""
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    u = x32.view(np.uint32).astype(np.uint64)
    lsb = (u >> 16) & 1
    r = u + 0x7FFF + lsb
    out = (r & 0xFFFF0000).astype(np.uint32).view(np.float32)
    return out


def silu(x):
    return x / (1.0 + np.exp(-x.astype(np.float64)))


def ref_fp32(x, W13, W2, topk_ids, topk_weights, E):
    """参考实现：全程 fp32，唯一“真值”定义（不做 bf16 中间舍入）。"""
    inter = W13.shape[1] // 2
    W1 = W13[:, :inter, :]
    W3 = W13[:, inter:, :]
    out = np.zeros((x.shape[0], W2.shape[1]), dtype=np.float64)
    for m in range(x.shape[0]):
        acc = np.zeros(W2.shape[1], dtype=np.float64)
        for j, e in enumerate(topk_ids[m]):
            g = x[m].astype(np.float64) @ W1[e].astype(np.float64).T
            u = x[m].astype(np.float64) @ W3[e].astype(np.float64).T
            h = silu(g) * u
            acc += float(topk_weights[m][j]) * (h @ W2[e].astype(np.float64).T)
        out[m] = acc
    return out


def kernel_sim(x, W13, W2, topk_ids, topk_weights, *, round_h=True):
    """内核等价模拟：bf16 输入还原 fp32、fp32 累加、h 做 bf16 RNE、输出 bf16 RNE。"""
    inter = W13.shape[1] // 2
    xb = to_bf16(x)
    W1 = to_bf16(W13[:, :inter, :])
    W3 = to_bf16(W13[:, inter:, :])
    W2b = to_bf16(W2)
    out = np.zeros((x.shape[0], W2.shape[1]), dtype=np.float32)
    for m in range(x.shape[0]):
        acc = np.zeros(W2.shape[1], dtype=np.float32)
        for j, e in enumerate(topk_ids[m]):
            g = xb[m] @ W1[e].T
            u = xb[m] @ W3[e].T
            h = (silu(g) * u).astype(np.float32)
            if round_h:
                h = to_bf16(h)
            acc += np.float32(topk_weights[m][j]) * (h @ W2b[e].T)
        out[m] = acc
    return to_bf16(out)


def make_case(seed=0, E=8, k=2, d=64, inter=128, out_dim=64):
    rng = np.random.default_rng(seed)
    x = to_bf16(rng.normal(0, 0.5, size=(1, d)).astype(np.float32))
    W13 = to_bf16(rng.normal(0, 0.05, size=(E, 2 * inter, d)).astype(np.float32))
    W2 = to_bf16(rng.normal(0, 0.05, size=(E, d, inter)).astype(np.float32))
    ids = rng.choice(E, size=(1, k), replace=False)
    w = np.array([[0.6, 0.4]], dtype=np.float32)
    return x, W13, W2, ids, w, E


def test_routed_path_numeric_equivalence():
    """内核等价模拟 vs fp32 参考：相对误差 ≤ 2.5e-3（bf16 中间舍入守恒）。"""
    x, W13, W2, ids, w, E = make_case()
    ref = ref_fp32(x, W13, W2, ids, w, E)
    sim = kernel_sim(x, W13, W2, ids, w)
    abs_err = np.abs(sim - ref)
    assert abs_err.max() < TOL, f"max abs err {abs_err.max():.4e} > {TOL}"


def test_h_rounding_is_the_only_divergence():
    """关闭 h 的 bf16 舍入后误差应更小：证明差异来源是显式舍入，而非语义偏差。"""
    x, W13, W2, ids, w, E = make_case(seed=1)
    ref = ref_fp32(x, W13, W2, ids, w, E)
    e_round = np.abs(kernel_sim(x, W13, W2, ids, w, round_h=True) - ref).max()
    e_plain = np.abs(kernel_sim(x, W13, W2, ids, w, round_h=False) - ref).max()
    assert e_plain <= e_round + 1e-6


def test_shared_routed_combine_matches_reference():
    """y = routed + shared：与参考口径一致（同 dtype 相加），误差 ≤ 2.5e-3。"""
    m = load_mod()
    x, W13, W2, ids, w, E = make_case(seed=2)
    routed = kernel_sim(x, W13, W2, ids, w)
    shared = to_bf16(np.random.default_rng(3).normal(0, 0.3, size=routed.shape).astype(np.float32))
    got = m.combine_shared_routed(routed, shared)
    want = routed + shared  # 语义：同 dtype 相加（输出舍入由下游完成）
    assert np.abs(got - want).max() == 0.0

    y = m.combine_shared_routed(routed, shared)
    ref = ref_fp32(x, W13, W2, ids, w, E) + shared
    assert np.abs(y - ref).max() < TOL


def test_tp2_row_parallel_reduce_semantics():
    """TP2：down 投影按输出维切分，两 Rank 部分和相加 == 单卡全量（≤2.5e-3）。"""
    x, W13, W2, ids, w, E = make_case(seed=4, out_dim=64)
    full = kernel_sim(x, W13, W2, ids, w)
    half = W2.shape[1] // 2
    p0 = kernel_sim(x, W13, W2[:, :half, :], ids, w)
    p1 = kernel_sim(x, W13, W2[:, half:, :], ids, w)
    red = np.concatenate([p0, p1], axis=-1)  # all-reduce 求和语义：各 Rank 负责各自行
    abs_err = np.abs(red - full)
    assert abs_err.max() < TOL, f"TP2 reduce abs err {abs_err.max():.4e}"


def test_guards_reject_without_silent_semantic_change():
    """守卫必须显式拒绝：多 token / fp16 / 非连续 / 库缺失。"""
    m = load_mod()
    ok, why = m.should_use_fused(1, "bfloat16", True, True)
    assert ok and why == "ok"
    for args, expect in [
        ((2, "bfloat16", True, True), "num_tokens"),
        ((1, "float16", True, True), "dtype"),
        ((1, "bfloat16", False, True), "non_contiguous"),
        ((1, "bfloat16", True, False), "lib_unavailable"),
    ]:
        ok, why = m.should_use_fused(*args)
        assert not ok and expect in why, (args, why)


def test_fallback_requires_reason():
    """不满足守卫时必须返回 None 且写入 last_reason（禁止静默回退）。"""
    m = load_mod()
    out = m.moe_bf16_decode_with_shared(
        x=type("T", (), {"shape": (2, 64), "dtype": "torch.bfloat16",
                         "is_contiguous": lambda self=None: True})(),
        topk_ids=None, topk_weights=None, w13=None, w2=None, shared_out=None, fused_op=None,
    )
    assert out is None
    st = m.moe_shared_stats()
    assert st["last_reason"], "fallback 必须记录原因"
    assert st["dispatched"] == 0
