"""gdn_fused — GDN decode（conv1d W=4 + delta-rule scan）单内核融合的 ctypes 接线层。

对应内核 ops/gfx936/lib/q4_gdn_conv_scan.hip，产线库 libq4gdncs.so。
语义与 vllm/third_party/flash_linear_attention/ops/fused_recurrent.py::
fused_recurrent_gated_delta_rule_packed_decode_kernel 逐项对齐（见内核头注释）。

设计原则（与 hc_fused 一致）：
  * 任何不满足前提的情形都返回 False，由调用方走原生产路径，绝不静默改语义；
  * 只在 num_tokens == 1（单 token decode）、batch 单序列、dtype/shape 全部匹配时启用；
  * 环境变量 Q4_GDN_FUSED=0 一键关闭（回退），Q4_GDN_LIB 可指定库路径。

真机未验证状态：本模块只做接线与前置换检查，数值等价需在 gfx936 上实测。
"""

from __future__ import annotations

import ctypes

from . import _libresolve
from .q4_decode_dispatcher import switch_enabled
import os

import torch

__all__ = ["gdn_conv_scan_decode", "gdn_fused_available", "gdn_fused_stats"]

_LIB = None
_LIB_TRIED = False
_STATS = {"calls": 0, "dispatched": 0, "fallback": 0, "last_reason": ""}

# 生产模型固定几何（config.text_config 派生）；不匹配一律回退
_HEAD_K_DIM = 128
_HEAD_V_DIM = 128


def _candidate_paths():
    """解析顺序见 _libresolve：ENV → INSTALLED → REPO → CWD（每次解析记录来源）。"""
    from . import _libresolve as _lr
    for _src, _p in _lr.candidates("libq4gdncs.so", "Q4_GDN_LIB"):
        if _p:
            yield _src, _p



def _load():
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    if not switch_enabled("gdn_conv_scan"):
        return None
    try:
        if not (torch.cuda.is_available() and torch.cuda.device_count() > 0):
            return None
    except Exception:
        return None
    seen = set()
    for _src, p in _candidate_paths():
        if not p or p in seen:
            continue
        seen.add(p)
        if not os.path.exists(p):
            continue
        try:
            _LIB = ctypes.CDLL(p)
            _libresolve.note("libq4gdncs.so", _src, p)
            return _LIB
        except OSError:
            continue
    return None


def gdn_fused_available() -> bool:
    return _load() is not None


def gdn_fused_stats():
    return dict(_STATS)


def _fail(reason: str) -> bool:
    _STATS["fallback"] += 1
    _STATS["last_reason"] = reason
    return False


_SIG = (
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
    ctypes.c_void_p,
)
_SIG_INDEXED = (
    *([ctypes.c_void_p] * 11),  # state/output pointers and device slot pointer
    *([ctypes.c_int] * 8),      # 3 slot bounds/strides + 5 geometry values
    ctypes.c_float, ctypes.c_void_p,
)


def _resolve(lib, tag: str, indexed: bool = False):
    fn = getattr(lib, tag, None)
    if fn is None:
        return None
    fn.restype = ctypes.c_int
    fn.argtypes = list(_SIG_INDEXED if indexed else _SIG)
    return fn


def gdn_conv_scan_decode(
    *,
    mixed_qkv: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    out: torch.Tensor,
    state_index: int | torch.Tensor,
    scale: float,
) -> bool:
    """单 token decode 的 conv+scan 融合。True=已下发融合内核；False=调用方走生产路径。"""
    _STATS["calls"] += 1
    lib = _load()
    if lib is None:
        return _fail("no_lib")

    try:
        if mixed_qkv.dim() != 2 or mixed_qkv.shape[0] != 1:
            return _fail("tokens")
        if not mixed_qkv.is_contiguous():
            return _fail("qkv_noncontig")
        conv_dim = mixed_qkv.shape[1]
        HV = a.shape[1]
        if a.dim() != 2 or a.shape[0] != 1 or b.shape != a.shape:
            return _fail("ab_shape")
        Hk = HV // 2
        if conv_dim != 2 * Hk * _HEAD_K_DIM + HV * _HEAD_V_DIM:
            return _fail("conv_dim")
        if not (a.is_contiguous() and b.is_contiguous()):
            return _fail("ab_noncontig")

        if conv_state.dim() != 3 or not conv_state.is_contiguous():
            return _fail("conv_state_layout")
        if conv_state.shape[1] != conv_dim or conv_state.shape[2] != 3:
            return _fail("conv_state_shape")
        indexed = isinstance(state_index, torch.Tensor)
        if indexed:
            if (not state_index.is_cuda or state_index.dtype != torch.int32
                    or state_index.numel() != 1 or not state_index.is_contiguous()):
                return _fail("device_slot_idx")
        elif state_index < 0 or state_index >= conv_state.shape[0]:
            return _fail("conv_state_idx")

        if ssm_state.dim() != 4 or not ssm_state.is_contiguous():
            return _fail("ssm_layout")
        if tuple(ssm_state.shape[1:]) != (HV, _HEAD_V_DIM, _HEAD_K_DIM):
            return _fail("ssm_shape")
        if ssm_state.dtype != torch.float32:
            return _fail("ssm_dtype")
        if not indexed and state_index >= ssm_state.shape[0]:
            return _fail("ssm_idx")

        if conv_w.dim() != 2 or conv_w.shape[0] != conv_dim or conv_w.shape[1] != 4:
            return _fail("conv_w_shape")
        if not conv_w.is_contiguous():
            return _fail("conv_w_noncontig")
        if conv_b is not None and (conv_b.numel() != conv_dim or not conv_b.is_contiguous()):
            return _fail("conv_b")

        if A_log.numel() != HV or dt_bias.numel() != HV:
            return _fail("gate_param_shape")
        if A_log.dtype != torch.float32:
            A_log = A_log.float()
        if dt_bias.dtype != torch.float32:
            dt_bias = dt_bias.float()

        if out.numel() != HV * _HEAD_V_DIM or not out.is_contiguous():
            return _fail("out")
        if out.dtype != mixed_qkv.dtype:
            return _fail("out_dtype")

        tag = None
        if mixed_qkv.dtype == torch.bfloat16 and conv_state.dtype == torch.bfloat16:
            tag = "q4_gdn_conv_scan_bb"
        elif mixed_qkv.dtype == torch.bfloat16 and conv_state.dtype == torch.float32:
            tag = "q4_gdn_conv_scan_bf"
        elif mixed_qkv.dtype == torch.float32 and conv_state.dtype == torch.float32:
            tag = "q4_gdn_conv_scan_ff"
        if tag is None:
            return _fail("dtype_combo")
        if indexed and tag != "q4_gdn_conv_scan_bf":
            return _fail("indexed_dtype_combo")
        fn = _resolve(lib, "q4_gdn_conv_scan_indexed_bf" if indexed else tag,
                      indexed=indexed)
        if fn is None:
            return _fail("symbol_missing")
        if conv_w.dtype != mixed_qkv.dtype or (conv_b is not None and conv_b.dtype != mixed_qkv.dtype):
            return _fail("conv_dtype")

        stream = torch.cuda.current_stream().cuda_stream
        args = (mixed_qkv.data_ptr(), conv_w.data_ptr(),
                conv_b.data_ptr() if conv_b is not None else None,
                a.data_ptr(), b.data_ptr(), A_log.data_ptr(),
                dt_bias.data_ptr(), out.data_ptr())
        geometry = (1, int(HV), int(Hk), _HEAD_K_DIM, int(conv_dim),
                    float(scale), ctypes.c_void_p(stream))
        if indexed:
            rc = fn(ssm_state.data_ptr(), args[0], conv_state.data_ptr(),
                    *args[1:], state_index.data_ptr(),
                    int(conv_state.stride(0)), int(ssm_state.stride(0)),
                    min(conv_state.shape[0], ssm_state.shape[0]), *geometry)
        else:
            rc = fn(ssm_state[state_index].data_ptr(), args[0],
                    conv_state[state_index].data_ptr(), *args[1:], *geometry)
        if rc != 0:
            return _fail(f"kernel_rc_{rc}")
        _STATS["dispatched"] += 1
        _STATS["last_reason"] = "ok"
        return True
    except Exception as exc:  # 任何异常都回退，绝不影响生产
        return _fail(f"exc_{type(exc).__name__}")
