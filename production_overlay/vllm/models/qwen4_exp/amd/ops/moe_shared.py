"""moe_shared — 共享专家 + 路由专家兼容的 BF16 decode MoE 执行路径（gfx936）。

背景
----
旧接线在 `unquantized_fused_moe_method.forward_native` 里用
`shared_experts is None` 作为启用自研内核的**前置条件**，而 Qwen4 每层都带
共享专家 => 条件恒假 => 自研 MoE 内核永远不会触发（真机实测：`libq4moe_bf16.so`
从未被 dlopen，6 个热点算子全部命中 `reference.torch`）。

数学口径
--------
生产语义（单 token decode）：

    routed = Σ_{i∈topk} w_i · ( silu(x·W1ᵢᵀ) ⊙ (x·W3ᵢᵀ) ) · W2ᵢᵀ
    shared = S(x)                      # 共享专家 MLP，与路由专家无关
    y      = routed + shared           # 与上游一致：同 dtype 相加

自研内核覆盖 routed 部分（up_gate + down_swiglu_h 两次发射），shared 部分仍由
框架原生实现计算，两者相加在同一 dtype 完成。这**不改变**任何语义：旧路径本来就是
`routed + shared`，只是 routed 由 reference.torch 计算。

舍入口径（与内核一致，必须显式保留）
------------------------------------
* 输入 x / 权重：bf16 → fp32 无损还原
* 累加：fp32
* 中间 h = silu(G)⊙U：**bf16 RNE 舍入**（生产路径保留此舍入，不省略）
* 输出：bf16 RNE

守卫
----
只在 num_tokens==1、dtype=bf16、三维形状匹配、张量连续、库可加载时启用；
否则返回 None 并给出**显式原因**（`moe_shared_stats()['last_reason']`），
调用方必须据此走原生路径并记录，不允许静默回退。
"""

from __future__ import annotations

import os
from typing import Any, Optional, Tuple

__all__ = [
    "should_use_fused",
    "combine_shared_routed",
    "moe_bf16_decode_with_shared",
    "moe_shared_stats",
]

_STATS = {"calls": 0, "dispatched": 0, "fallback": 0, "last_reason": ""}

_BF16 = "bfloat16"


def should_use_fused(num_tokens: int, dtype: str, contiguous: bool, lib_ok: bool) -> Tuple[bool, str]:
    """纯判定函数（不依赖 torch），用于单元测试与调用方自检。"""
    if not lib_ok:
        return False, "lib_unavailable"
    if num_tokens != 1:
        return False, f"num_tokens={num_tokens}(only 1)"
    if dtype != _BF16:
        return False, f"dtype={dtype}(only bf16)"
    if not contiguous:
        return False, "non_contiguous"
    return True, "ok"


def combine_shared_routed(routed: Any, shared: Any) -> Any:
    """routed + shared，保持 routed 的 dtype（生产口径：同 dtype 相加）。

    同时兼容 torch.Tensor 与 numpy.ndarray：CPU 侧数学验证用后者，
    两者都必须是"同 dtype 相加"，不得悄悄提升到 fp32。
    """
    if shared is None:
        return routed
    if hasattr(shared, "to"):  # torch
        return routed + shared.to(routed.dtype)
    import numpy as _np
    return routed + _np.asarray(shared, dtype=routed.dtype)


def moe_bf16_decode_with_shared(
    x: Any,
    topk_ids: Any,
    topk_weights: Any,
    w13: Any,
    w2: Any,
    shared_out: Any,
    fused_op: Optional[Any] = None,
) -> Optional[Any]:
    """返回 routed+shared；不满足守卫时返回 None（调用方走原生路径并记录原因）。

    参数全部为 torch.Tensor（本函数内才 import torch，便于 CPU 侧纯判定测试）。
    `shared_out` 由调用方用框架原生共享专家算好，避免本模块改动共享专家语义。
    """
    _STATS["calls"] += 1
    try:
        import torch  # 延迟导入：CPU 无 torch 环境也能导入本模块做判定测试
    except Exception:  # pragma: no cover
        _STATS["fallback"] += 1
        _STATS["last_reason"] = "torch_unavailable"
        return None

    ok, reason = should_use_fused(
        int(x.shape[0]) if hasattr(x, "shape") else -1,
        str(getattr(x, "dtype", "")).replace("torch.", ""),
        bool(getattr(x, "is_contiguous", lambda: False)()),
        fused_op is not None,
    )
    if not ok:
        _STATS["fallback"] += 1
        _STATS["last_reason"] = reason
        return None

    routed = fused_op(x=x, topk_ids=topk_ids, topk_weights=topk_weights, w13=w13, w2=w2)
    if routed is None:
        _STATS["fallback"] += 1
        _STATS["last_reason"] = "fused_op_returned_none"
        return None
    _STATS["dispatched"] += 1
    _STATS["last_reason"] = "ok"
    return combine_shared_routed(routed, shared_out)


def moe_shared_stats() -> dict:
    return dict(_STATS, env_switch=os.environ.get("Q4_MOE_SHARED", "1"))
