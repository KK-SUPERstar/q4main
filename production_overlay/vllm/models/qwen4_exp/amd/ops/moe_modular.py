"""moe_modular — R22 自研 HIP MoE 接入真实模块化路径（TritonExpertsFL.apply）。

背景：R16 把自研入口接在 UnquantizedFusedMoEMethod.apply_monolithic，但真机
日志（serve928_verify.log:171-172）显示 Qwen4 实际走 modular：
  MoERunner → forward_modular → TritonExpertsFL.apply → FlagGems Triton GEMM。
monolithic 分支从未执行（R21 探针也只见到初始化期的 moe_shared_stats 调用）。

本模块提供：
  * moe_modular_guard —— 纯判定（不依赖 lib / 不产生 GPU 同步），返回 (ok, reason)
  * moe_modular_attempt —— 执行层；守卫通过则调用 moe_fused.moe_bf16_decode_m1，
    返回 [M, K] bf16 或 None（None 表示回退原路径，绝不改语义）
  * 统计出口：Q4_MOE_MODULAR_STATS_FILE（节流落盘 + atexit 兜底）
"""

from __future__ import annotations

import os

import torch

_STATE = {"installed": False}
_STATS = {"calls": 0, "dispatched": 0, "fallback": 0, "last_reason": "",
          "m_hist": {}}

_STATS_ENV = "Q4_MOE_MODULAR_STATS_FILE"


def _dump(force: bool = False) -> None:
    p = os.environ.get(_STATS_ENV, "")
    if not p:
        return
    if os.environ.get("Q4_MOE_MODULAR_STATS_PER_PID", "") == "1":
        p = f"{p}.p{os.getpid()}"
    if not force and (_STATS["calls"] % 25) != 0:
        return
    try:
        import json
        with open(p, "w") as f:
            json.dump(_STATS, f, ensure_ascii=False)
    except Exception:
        pass


def _install_atexit() -> None:
    if _STATE["installed"]:
        return
    _STATE["installed"] = True
    try:
        import atexit
        atexit.register(lambda: _dump(force=True))
    except Exception:
        pass


def _dname(t) -> str:
    return str(getattr(t, "dtype", "")).replace("torch.", "")


def moe_modular_guard(
    hidden,
    w1,
    w2,
    topk_ids,
    topk_weights,
    activation,
    global_num_experts,
    expert_map,
    apply_router_weight_on_input,
    quant_dtype=None,
    weight_quant_dtype=None,
    extra_quant=False,
    bias_or_scale=False,
    clamp_limit=None,
    expert_tokens_meta=None,
    fused_fn_ok=True,
):
    """纯判定：返回 (ok: bool, reason: str)。不读设备值，不做同步。"""
    if not fused_fn_ok:
        return False, "fused_lib_unavailable"
    try:
        if hidden.dim() != 2:
            return False, f"x_rank={hidden.dim()}"
        M = int(hidden.shape[0])
        K = int(hidden.shape[1])
        if M < 1 or M > 8:
            return False, f"tokens:{M}(1..8)"
        if _dname(hidden) != "bfloat16":
            return False, f"dtype={_dname(hidden)}"
        if not bool(hidden.is_contiguous()):
            return False, "x_noncontig"
        if w1 is None or w2 is None:
            return False, "weight_missing"
        if w1.dim() != 3 or w2.dim() != 3:
            return False, "w_rank"
        if _dname(w1) != "bfloat16" or _dname(w2) != "bfloat16":
            return False, "w_dtype"
        if not (bool(w1.is_contiguous()) and bool(w2.is_contiguous())):
            return False, "w_contig"
        pool, n1, k = int(w1.shape[0]), int(w1.shape[1]), int(w1.shape[2])
        pool2, n2, k2 = int(w2.shape[0]), int(w2.shape[1]), int(w2.shape[2])
        if pool != pool2 or pool < 1:
            return False, "pool_mismatch"
        if n1 != 2 * k2 or n2 != k or k != K:
            return False, f"shape_mismatch n1={n1} n2={n2} k={k} k2={k2} K={K}"
        if k % 8 != 0 or k2 % 8 != 0:
            return False, "k_align"
        gne = int(global_num_experts) if global_num_experts is not None else -1
        if gne not in (-1, pool):
            return False, f"global_experts={gne} pool={pool}"
        em = expert_map
        if em is not None and int(getattr(em, "numel", lambda: 0)()) != 0:
            return False, "expert_map_nonempty"
        if bool(apply_router_weight_on_input):
            return False, "apply_router_weight_on_input=True"
        act = getattr(activation, "value", str(activation))
        if str(act) != "silu":
            return False, f"activation={act}"
        if quant_dtype is not None or weight_quant_dtype is not None:
            return False, f"quantized:{quant_dtype}/{weight_quant_dtype}"
        if extra_quant:
            return False, "quantized_flags"
        if bias_or_scale:
            return False, "bias_or_scale_present"
        if clamp_limit not in (None, 0, 0.0):
            return False, f"clamp_limit={clamp_limit}"
        if expert_tokens_meta is not None:
            return False, "expert_tokens_meta"
        if topk_ids is None or topk_ids.dim() != 2:
            return False, "ids_rank"
        if int(topk_ids.shape[0]) != M:
            return False, "ids_rows"
        if int(topk_ids.shape[1]) != 8:
            return False, f"top_k={int(topk_ids.shape[1])}"
        if topk_weights is None or int(topk_weights.numel()) != M * 8:
            return False, "weights_len"
        return True, "ok"
    except Exception as e:  # 判定异常按拒绝处理
        return False, f"guard_exc:{type(e).__name__}"


def moe_modular_attempt(
    hidden,
    w1,
    w2,
    topk_weights,
    topk_ids,
    activation,
    global_num_experts,
    expert_map,
    apply_router_weight_on_input,
    quant_config=None,
    extra_quant=False,
    bias_or_scale=False,
    clamp_limit=None,
    expert_tokens_meta=None,
    fused_op=None,
):
    """执行层：成功返回 [M, K] bf16；None 表示回退原路径。"""
    _STATS["calls"] += 1
    _install_atexit()
    if fused_op is None:
        try:
            from . import moe_fused as _mf
            if os.environ.get("Q4_MOE_SLOTS", "1") == "1":
                fused_op = getattr(_mf, "moe_bf16_decode_best", None)
            else:
                fused_op = getattr(_mf, "moe_bf16_decode_m1", None)
            fused_ok = bool(_mf.moe_fused_available())
        except Exception:
            fused_op, fused_ok = None, False
    else:
        fused_ok = True
    ok, reason = moe_modular_guard(
        hidden, w1, w2, topk_ids, topk_weights, activation,
        global_num_experts, expert_map, apply_router_weight_on_input,
        quant_dtype=getattr(quant_config, "quant_dtype", None) if quant_config is not None else None,
        weight_quant_dtype=getattr(quant_config, "weight_quant_dtype", None) if quant_config is not None else None,
        extra_quant=extra_quant, bias_or_scale=bias_or_scale,
        clamp_limit=clamp_limit, expert_tokens_meta=expert_tokens_meta,
        fused_fn_ok=(fused_ok and fused_op is not None),
    )
    if not ok:
        _STATS["fallback"] += 1
        _STATS["last_reason"] = f"mod:{reason}"
        _dump()
        return None
    try:
        out = fused_op(x=hidden, topk_ids=topk_ids, topk_weights=topk_weights,
                       w13=w1, w2=w2)
        if out is None:
            _STATS["fallback"] += 1
            _STATS["last_reason"] = "mod:fused_op_returned_none"
            _dump()
            return None
        m = str(int(hidden.shape[0]))
        _STATS["m_hist"][m] = int(_STATS["m_hist"].get(m, 0)) + 1
        _STATS["dispatched"] += 1
        _STATS["last_reason"] = "mod:ok"
        _dump()
        return out
    except Exception as e:
        _STATS["fallback"] += 1
        _STATS["last_reason"] = f"mod:exc:{type(e).__name__}:{e}"
        _dump()
        return None


def moe_modular_stats() -> dict:
    return dict(_STATS)
