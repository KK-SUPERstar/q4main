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
    "moe_monolithic_attempt",
    "moe_monolithic_guard",
    "compute_shared_sync",
    "moe_shared_stats",
]

_STATS = {"calls": 0, "dispatched": 0, "fallback": 0, "last_reason": ""}

_BF16 = "bfloat16"


def should_use_fused(num_tokens: int, dtype: str, contiguous: bool, lib_ok: bool) -> Tuple[bool, str]:
    """纯判定函数（不依赖 torch），用于单元测试与调用方自检。"""
    if not lib_ok:
        return False, "lib_unavailable"
    if not (1 <= num_tokens <= 8):
        return False, f"num_tokens={num_tokens}(only 1..8)"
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


# ---------------------------------------------------------------- monolithic --
# 背景：Qwen4 的 FusedMoE 走 monolithic 路径（router 在 MoE 内部），
# forward_native 的 Q4_MOE_FUSED_DISPATCH 永不被评估（真机实证 libq4moe_bf16.so
# 从未加载）。monolithic 的 routing 语义（分组/偏置/sink/scaling/expert_map）由
# Triton kernel 内部完成，自研快路径只覆盖"最简 routing 子集 + 单共享专家融合
# 最后一行"的可证明等价情形，其余一律显式拒绝并记录原因。

MONO_DEFAULT_TOP_K = 4


def moe_monolithic_guard(layer, x, router_logits, fused_fn_ok: bool) -> tuple:
    """纯判定（不依赖 torch，CPU 可测）：返回 (ok, reason)。"""
    if not fused_fn_ok:
        return False, "fused_lib_unavailable"
    if getattr(x, "dim", lambda: -1)() != 2 or not (1 <= tuple(x.shape)[0] <= 8):
        return False, f"x_shape={tuple(x.shape)}(only [1..8,H])"
    if str(getattr(x, "dtype", "")).replace("torch.", "") != "bfloat16":
        return False, f"dtype={getattr(x, 'dtype', '')}"
    if getattr(router_logits, "dim", lambda: -1)() != 2 or tuple(router_logits.shape)[0] != tuple(x.shape)[0]:
        return False, "router_logits_rows_mismatch"
    if getattr(layer, "w13_weight", None) is None or getattr(layer, "w2_weight", None) is None:
        return False, "weight_missing"
    for attr, val in (
        ("num_expert_group", (None, 0, 1)),
        ("topk_group", (None, 1)),
        ("e_score_correction_bias", (None,)),
        ("routing_sink", (None, False)),
        ("routed_scaling_factor", (None, 1.0)),
    ):
        got = getattr(layer, attr, None)
        if got not in val:
            return False, f"{attr}={got} unsupported"
    if getattr(layer, "apply_router_weight_on_input", False):
        return False, "apply_router_weight_on_input=True"
    em = getattr(layer, "expert_map", None)
    if em is not None and not (hasattr(em, "numel") and em.numel() == 0):
        return False, "expert_map_nonempty"
    # R16: 本快路径 combine 为 softmax(top-k)+renorm 口径；sigmoid/sqrtsoftplus 或
    # 未 renorm 路由与之不等价，显式拒绝。
    _mc = getattr(layer, "moe_config", None)
    _sf = getattr(_mc, "scoring_func", None)
    if _sf is not None and _sf != "softmax":
        return False, f"scoring_func={_sf}"
    _rn = getattr(_mc, "renormalize", None)
    if _rn is not None and _rn is not True:
        return False, f"renormalize={_rn}"
    # 融合共享专家：1 = 融合行在最后一行（需拆分）；0 = 未融合（全是 routed）
    nfse = getattr(layer, "num_fused_shared_experts", 0)
    if nfse not in (0, 1):
        return False, f"num_fused_shared_experts={nfse}(require 0|1)"
    return True, "ok"


def moe_monolithic_attempt(layer, x, router_logits, fused_op, top_k: int = MONO_DEFAULT_TOP_K):
    """monolithic 自研快路径：routing 子集 + routed 自研核 + 共享专家（融合最后一行）。

    返回 None 表示守卫不满足或执行失败，调用方回退原路径；reason 记入 stats。
    """
    _STATS["calls"] += 1
    ok, reason = moe_monolithic_guard(layer, x, router_logits, fused_op is not None)
    if not ok:
        _STATS["fallback"] += 1
        _STATS["last_reason"] = f"mono:{reason}"
        return None
    try:
        import torch
        _n_shared = 1 if getattr(layer, "num_fused_shared_experts", 0) == 1 else 0
        _n_routed = layer.w13_weight.shape[0] - _n_shared  # 融合时最后一行才是共享专家
        _w13_r = layer.w13_weight[:_n_routed]
        _w2_r = layer.w2_weight[:_n_routed]
        _k = min(int(top_k), int(router_logits.shape[1]))
        # R16: per-token top-k (dim=-1)ï¼ä¸çäº§ softmax+renorm åå£å¾
        _vals, _ids = torch.topk(router_logits, _k, dim=-1)  # [M,_k]
        _w = torch.softmax(_vals, dim=-1).to(torch.bfloat16)
        routed = fused_op(x=x, topk_ids=_ids, topk_weights=_w, w13=_w13_r, w2=_w2_r)
        if routed is None:
            _STATS["fallback"] += 1
            _STATS["last_reason"] = "mono:fused_op_returned_none"
            return None
        if _n_shared == 0:  # 未融合共享专家：routed 即全部，语义不变
            _STATS["dispatched"] += 1
            _STATS["last_reason"] = "mono:ok_no_shared"
            return routed
        # 共享专家 = 融合表最后一行：silu(g)⊙u @ W2ᵀ（bf16 口径，torch 原生）
        _w13_s = layer.w13_weight[-1:]
        _w2_s = layer.w2_weight[-1:]
        _inter = _w13_s.shape[1] // 2
        _g = torch.nn.functional.linear(x, _w13_s[:, :_inter, :].squeeze(0))
        _u = torch.nn.functional.linear(x, _w13_s[:, _inter:, :].squeeze(0))
        _h = (torch.nn.functional.silu(_g.float()) * _u.float())
        shared = torch.nn.functional.linear(
            _h.to(torch.bfloat16), _w2_s.squeeze(0)
        ).to(torch.bfloat16)  # R16: w2=[pool,hidden,inter]ï¼F.linear weight [out,in]ï¼æ§ .t() ä¼å¨é¦æ¬¡çæ¥å¥æ¶å°ºå¯¸æ¥éé»é»åé
        _STATS["dispatched"] += 1
        _STATS["last_reason"] = "mono:ok"
        return combine_shared_routed(routed, shared)
    except Exception as _e:  # 执行期任何异常都不吞：记录并回退
        _STATS["fallback"] += 1
        _STATS["last_reason"] = f"mono:exc:{type(_e).__name__}"
        return None


def compute_shared_sync(shared_experts, shared_experts_input, x):
    """非 monolithic 路径：共享专家对象存在时的同步计算（框架原生模块前向）。

    shared_experts._layer 即共享 MLP（nn.Module），直接前向 = 框架原生语义。
    返回 None 表示不可用（调用方回退原路径）。
    """
    try:
        import torch  # noqa: F401
    except Exception:
        return None
    try:
        inp = shared_experts_input if shared_experts_input is not None else x
        mod = getattr(shared_experts, "_layer", None)
        if mod is None:
            return None
        return mod(inp)
    except Exception:
        return None
