"""gemv_fused — 通用 Decode GEMV 的 NT 布局快路径接线层（R06）。

对应内核：ops/gfx936/lib/q4_gemv_bf16_nt.hip :: q4_gemv_bf16_nt
布局：W [N, K] 行主序（生产 Linear 权重原生布局，零拷贝）。

设计原则（与 moe_fused/gdn_fused 一致）：
  * 前提不满足返回 None，调用方走原路径；
  * Q4_GEMV_FUSED=0 环境变量一键关闭；Q4_GEMV_LIB 指定库路径。

真机未验证：本模块只做接线与前置换检查，数值等价由 CPU 差分覆盖。
"""

from __future__ import annotations

import ctypes

from . import _libresolve
from .q4_decode_dispatcher import switch_enabled
import os

import torch

__all__ = ["gemv_bf16_nt", "gemv_fused_available", "gemv_fused_stats"]

_LIB = None
_LIB_TRIED = False
_STATS = {"calls": 0, "dispatched": 0, "fallback": 0, "last_reason": ""}


def _candidate_libs():
    """解析顺序见 _libresolve：ENV → INSTALLED → REPO → CWD（每次解析记录来源）。"""
    from . import _libresolve as _lr
    for _src, _p in _lr.candidates("libq4gemv_bf16_nt.so", "Q4_GEMV_LIB"):
        if _p:
            yield _src, _p



def _load():
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    if not switch_enabled("lm_head_gemv"):
        _STATS["last_reason"] = "disabled_by_env"
        return None
    for _src, p in _candidate_libs():
        if not p or not os.path.exists(p):
            continue
        try:
            lib = ctypes.CDLL(p)
            _libresolve.note('libq4gemv_bf16_nt.so', _src, p)
            lib.q4_gemv_bf16_nt.restype = ctypes.c_int
            lib.q4_gemv_bf16_nt.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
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


def gemv_bf16_nt(x, weight, bias=None):
    """x: [M, K] bf16；weight: [N, K] bf16（生产 Linear 原生布局）。
    返回 [M, N] bf16；前提不满足返回 None。"""
    _STATS["calls"] += 1
    lib = _load()
    if lib is None:
        _STATS["fallback"] += 1
        return None
    try:
        if x.dim() != 2 or weight.dim() != 2:
            _STATS["last_reason"] = "rank"
            _STATS["fallback"] += 1
            return None
        if x.shape[1] != weight.shape[1]:
            _STATS["last_reason"] = "k_mismatch"
            _STATS["fallback"] += 1
            return None
        M, K = x.shape
        N = weight.shape[0]
        if M < 1 or M > 16 or K % 8 != 0:
            _STATS["last_reason"] = "shape"
            _STATS["fallback"] += 1
            return None
        if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            _STATS["last_reason"] = "dtype"
            _STATS["fallback"] += 1
            return None
        if not (x.is_contiguous() and weight.is_contiguous()):
            _STATS["last_reason"] = "contig"
            _STATS["fallback"] += 1
            return None
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
        st = _stream(x)
        rc = lib.q4_gemv_bf16_nt(x.data_ptr(), weight.data_ptr(), out.data_ptr(),
                                M, K, N, st)
        if rc != 0:
            _STATS["last_reason"] = f"rc:{rc}"
            _STATS["fallback"] += 1
            return None
        if bias is not None:
            out = out + bias.to(torch.bfloat16)
        _STATS["dispatched"] += 1
        return out
    except Exception as e:
        _STATS["last_reason"] = f"exc:{type(e).__name__}:{e}"
        _STATS["fallback"] += 1
        return None


def gemv_fused_available():
    return _load() is not None


def gemv_fused_stats():
    return dict(_STATS)
