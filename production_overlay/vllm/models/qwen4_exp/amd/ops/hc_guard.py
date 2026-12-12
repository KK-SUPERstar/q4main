"""HC gate-mix 形状分派决策（纯 Python，无 torch 依赖，可在 CPU 节点单测）。

背景（r8 真机 VMFault）：`_hc_gate_mix_kernel` 的索引按
``stream*HC_DIM + offs`` 覆盖 ``[0, DIM)``，隐含前提是 ``x`` 与 ``gate``
同为 ``[M, HC*HC_DIM]`` 且内层 stride=1。`mix()` 路径若拿到未复制的
``hidden``（``[M, HC_DIM]``）就会越界读，触发 VMFault。

本模块只负责判定该走融合核、PyTorch 回退（把 ``[M, HC_DIM]`` 复制成
``[M, HC*HC_DIM]`` 后按数学式求值），还是拒绝：
  block_input[n, j] = (1/HC) * sum_s sigmoid(gate[n, s*HC_DIM+j]) * x[n, s*HC_DIM+j]
"""
from __future__ import annotations

FUSED = "fused"
REF = "ref"
REJECT = "reject"


def gate_mix_plan(
    x_shape: tuple[int, int],
    x_inner_stride: int,
    gate_shape: tuple[int, int],
    gate_inner_stride: int,
    hc_count: int,
) -> str:
    """返回 FUSED / REF / REJECT。

    FUSED：形状与 stride 完全满足 kernel 前提，可调融合核。
    REF：仅列宽需要复制（``[M, HC_DIM]`` -> ``[M, HC*HC_DIM]``）或内层
         非连续，交给 PyTorch 安全实现，禁止启动 kernel。
    REJECT：列宽既不是 HC_DIM 也不是 HC*HC_DIM，或行数/分组不合法，
         无法定义数学语义，必须显式报错而不是猜。
    """
    if len(x_shape) != 2 or len(gate_shape) != 2:
        return REJECT
    if hc_count < 1:
        return REJECT
    n_gate, dim = gate_shape
    n_x, x_dim = x_shape
    if dim <= 0 or dim % hc_count != 0:
        return REJECT
    if n_x != n_gate:
        return REJECT
    hc_dim = dim // hc_count
    if x_inner_stride != 1 or gate_inner_stride != 1:
        return REF
    if x_dim == dim:
        return FUSED
    if x_dim == hc_dim:
        return REF
    return REJECT
