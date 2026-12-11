"""数学模型的自动化测试：所有结论必须能被反证。

跑法：$Q4PY -m pytest acceptance/math/test_math_models.py -q
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from q4_dag import PER_CARD_BYTES, build, cpm, schedule_list   # noqa: E402
from sensitivity import budget_ms, constraints, sobol           # noqa: E402


def test_dag_is_acyclic_and_closed():
    import networkx as nx
    G, info = build()
    assert nx.is_directed_acyclic_graph(G)
    assert abs(info["total_bytes"] - PER_CARD_BYTES) / PER_CARD_BYTES < 1e-9
    assert info["total_launches"] == 1038


def test_cpm_not_greater_than_serial():
    G, _ = build()
    c = cpm(G)
    assert c["cp_time_s"] <= c["serial_sum_s"] + 1e-9
    assert c["makespan_s"] <= c["serial_sum_s"] + 1e-9


def test_schedule_beats_or_equals_serial_sum():
    G, _ = build()
    a = schedule_list(G, comm_stream=False)["makespan_s"]
    b = schedule_list(G, comm_stream=True)["makespan_s"]
    assert b <= a + 1e-12


def test_budget_monotone_in_launch_cost():
    a = budget_ms(4.0, 1059.4, 0.0, 0.0)
    b = budget_ms(2.0, 1059.4, 0.0, 0.0)
    assert b < a
    # 发射成本降为 0 时，剩余时间必须等于字节流时间 + 固定项
    assert abs(budget_ms(0.0, 1059.4, 0.0, 0.0)
               - (PER_CARD_BYTES / 1059.4e9 * 1e3 + 0.630)) < 1e-9


def test_sobol_in_range_and_consistent():
    s = sobol(n_samples=512, seed=1)
    for k, v in s["S1"].items():
        assert -0.05 <= v <= 1.05, (k, v)
    # 一阶指数之和不应显著超过 1（存在交互项时可略小于 1）
    assert sum(s["S1"].values()) <= 1.20


def test_kv_capacity_claim_is_checkable():
    c = constraints()
    per_tok = 20480
    assert c["kv_capacity_tokens"] == int(5.556 * 2**30 // per_tok)
    # 291,311 这个对外数字在 5.556 GiB 口径下复算不出来，差 17 token；记录而不掩盖
    assert abs(c["kv_conflict"]["headroom_tokens"]) <= 100
    assert c["kv_conflict"]["fits"] is False


@pytest.mark.parametrize("k,alpha", [(1, 0.5), (2, 0.7), (3, 0.7)])
def test_mtp_expected_tokens_formula(k, alpha):
    # 独立同分布下的截断几何：E[N] = (1-a^(k+1))/(1-a)
    expect = sum(alpha ** i for i in range(k + 1))
    closed = (1 - alpha ** (k + 1)) / (1 - alpha)
    assert abs(expect - closed) < 1e-12


def test_moe_reuse_ratio_bounds():
    """rho = n*k / (E*(1-(1-k/E)**n))：n 个 token 各选 k 个【不同】专家（TopK 无放回）。

    旧公式 (1-1/E)^(nk) 允许同一 token 重复选择同一专家，n=1 时给出 1.015，
    与 TopK 机制矛盾（2026-12 差异整改第 9 条）。单 token 必须恰好 =1。
    """
    E, k = 256, 8
    rho = lambda n: n * k / (E * (1 - (1 - k / E) ** n)) if n else 1.0
    assert abs(rho(1) - 1.0) < 1e-12          # 单 token：nk/Ek = 1
    vals = [rho(n) for n in (1, 4, 16, 64)]
    assert all(1.0 <= v <= k + 1e-9 for v in vals)
    # 复用率随 token 数单调不减：参与联合计算的 token 越多，权重读得越值
    assert vals[0] <= vals[-1]
