"""moe_fused — R06 BF16 MoE decode 快路径接线层（gfx936 自定义内核）。

对应内核：ops/gfx936/lib/q4_moe_bf16_grouped_indirect.hip
  q4_moe_grouped_bf16_indirect  up_gate：h[e,m,n] = Σ_k W13[eid,n,k]·x[m,k]（输入广播）
  q4_moe_down_swiglu_h          down：Y[e,m,n] = Σ_k bf16(silu(gate)·up)·W2[eid,n,k]

数学口径（与 acceptance/math/test_moe_bf16_indirect_cpu.py 一致）：
  bf16 输入 RNE 还原 fp32、fp32 累加、bf16 RNE 存储；差分容差 2.5e-3（累加顺序差异）。
  生产语义 bf16(G⊙U) 中间舍入：候选内核显式执行该次舍入。

发射预算（单 token decode，每层 MoE）：up_gate 1 次 + down 1 次 = 2 次自定义发射
（旧路径 4 GEMM + 2 elementwise = 6 次）。combine（topk_weights 加权求和）在
torch 内单算子完成，与生产路径口径一致（上游 moe_kernel 同样含 combine）。

设计原则（与 gdn_fused/hc_fused 一致）：
  * 任何不满足前提的情形返回 None，由调用方走原生产路径，绝不静默改语义；
  * 只在 x.shape[0]==1（单 token decode）、dtype/shape/contiguity 全部匹配时启用；
  * 环境变量 Q4_MOE_FUSED=0 一键关闭（回退），Q4_MOE_LIB 可指定库路径。

真机未验证状态：本模块只做接线与前置换检查，数值等价已在 CPU 差分验证
（acceptance/math/test_moe_bf16_indirect_cpu.py），GPU 实测待真机。
"""

from __future__ import annotations

import ctypes

from . import _libresolve
from .q4_decode_dispatcher import switch_enabled
import os

import torch

__all__ = ["moe_bf16_decode", "moe_fused_available", "moe_fused_stats"]

_LIB = None
_LIB_TRIED = False
_STATS = {"calls": 0, "dispatched": 0, "fallback": 0, "last_reason": ""}


def _candidate_libs():
    """解析顺序见 _libresolve：ENV → INSTALLED → REPO → CWD（每次解析记录来源）。"""
    from . import _libresolve as _lr
    for _src, _p in _lr.candidates("libq4moe_bf16.so", "Q4_MOE_LIB"):
        if _p:
            yield _src, _p



def _load():
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    if not switch_enabled("moe_up_gate"):
        _STATS["last_reason"] = "disabled_by_env"
        return None
    for _src, p in _candidate_libs():
        if not p or not os.path.exists(p):
            continue
        try:
            lib = ctypes.CDLL(p)
            version = getattr(lib, "q4_moe_candidate_abi_version", None)
            if version is None:
                _STATS["last_reason"] = f"candidate_abi_missing:{p}"
                continue
            version.restype = ctypes.c_int
            if version() != 2:
                _STATS["last_reason"] = f"candidate_abi_mismatch:{p}"
                continue
            _libresolve.note('libq4moe_bf16.so', _src, p)
            lib.q4_moe_grouped_bf16_indirect.restype = ctypes.c_int
            lib.q4_moe_grouped_bf16_indirect.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.q4_moe_down_swiglu_h.restype = ctypes.c_int
            lib.q4_moe_down_swiglu_h.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            _LIB = lib
            _STATS["last_reason"] = f"loaded:{p}"
            return lib
        except OSError as e:
            _STATS["last_reason"] = f"load_fail:{p}:{e}"
    _STATS["last_reason"] = "no_lib"
    return None


def _stream(x):
    try:
        return ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
    except Exception:
        return None


def moe_bf16_decode(x, topk_ids, topk_weights, w13, w2):
    """单 token BF16 MoE decode：返回 combine 后的 [N_hidden] bf16；前提不满足返回 None。

    x:            [1, K] bf16（广播给全部路由专家）
    topk_ids:     [E] 或 [1,E] int32/int64（本地专家 id，< pool）
    topk_weights: [E] bf16/fp32 路由权重
    w13:          [pool, N1, K] bf16（gate+up 拼接，列并行）
    w2:           [pool, N2, K2] bf16（down，N1=2*K2，N2=K）
    """
    _STATS["calls"] += 1
    lib = _load()
    if lib is None:
        _STATS["fallback"] += 1
        return None
    try:
        if x.dim() != 2 or x.shape[0] != 1:
            _STATS["last_reason"] = "not_single_token"
            _STATS["fallback"] += 1
            return None
        if x.dtype != torch.bfloat16 or not x.is_contiguous():
            _STATS["last_reason"] = "x_dtype_contig"
            _STATS["fallback"] += 1
            return None
        if w13.dim() != 3 or w2.dim() != 3:
            _STATS["last_reason"] = "w_rank"
            _STATS["fallback"] += 1
            return None
        if not (w13.is_contiguous() and w2.is_contiguous()):
            _STATS["last_reason"] = "w_contig"
            _STATS["fallback"] += 1
            return None
        if w13.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
            _STATS["last_reason"] = "w_dtype"
            _STATS["fallback"] += 1
            return None
        pool, n1, k = w13.shape
        pool2, n2, k2 = w2.shape
        if pool != pool2 or k % 8 != 0 or k2 % 8 != 0:
            _STATS["last_reason"] = "shape_mismatch"
            _STATS["fallback"] += 1
            return None
        if w13.shape[2] != x.shape[1]:
            _STATS["last_reason"] = "k_vs_x"
            _STATS["fallback"] += 1
            return None
        if n1 != 2 * k2 or n2 != k:
            _STATS["last_reason"] = "gate_up_down_shape"
            _STATS["fallback"] += 1
            return None
        if topk_ids.ndim not in (1, 2) or (topk_ids.ndim == 2 and topk_ids.shape[0] != 1):
            _STATS["last_reason"] = "ids_shape"
            _STATS["fallback"] += 1
            return None
        ids = topk_ids.reshape(-1).to(torch.int32).contiguous()
        E = ids.numel()
        if E != 8:
            _STATS["last_reason"] = "E_range"
            _STATS["fallback"] += 1
            return None
        if topk_weights.ndim not in (1, 2) or topk_weights.numel() != E:
            _STATS["last_reason"] = "w_len"
            _STATS["fallback"] += 1
            return None
        w = topk_weights.reshape(-1).to(torch.float32).contiguous()

        h = torch.empty((E, 1, n1), dtype=torch.bfloat16, device=x.device)
        y = torch.empty((E, 1, n2), dtype=torch.bfloat16, device=x.device)
        st = _stream(x)
        rc1 = lib.q4_moe_grouped_bf16_indirect(
            w13.data_ptr(), x.data_ptr(), h.data_ptr(), ids.data_ptr(),
            E, n1, k, 1, 1, pool, st)
        if rc1 != 0:
            _STATS["last_reason"] = f"rc_up:{rc1}"
            _STATS["fallback"] += 1
            return None
        rc2 = lib.q4_moe_down_swiglu_h(
            h.data_ptr(), w2.data_ptr(), y.data_ptr(), ids.data_ptr(),
            E, n2, k2, 1, 1, pool, st)
        if rc2 != 0:
            _STATS["last_reason"] = f"rc_down:{rc2}"
            _STATS["fallback"] += 1
            return None
        # combine：y_out[n] = Σ_e w_e · y[e, n]（fp32 累加，与上游 moe_kernel 同口径）
        out = y.reshape(E, n2).to(torch.float32).mul(w.reshape(E, 1)).sum(0).to(torch.bfloat16)
        _STATS["dispatched"] += 1
        return out
    except Exception as e:  # 任何意外都回退，绝不静默改语义
        _STATS["last_reason"] = f"exc:{type(e).__name__}:{e}"
        _STATS["fallback"] += 1
        return None


def moe_fused_available():
    return _load() is not None


def moe_fused_stats():
    return dict(_STATS)
