# SPDX-License-Identifier: Apache-2.0
"""Opt-in gfx936 split-K GEMV hook for Qwen4Exp BF16 decode.

R09（① reduce 融合）：默认加载融合库 libq4gemv_nt_splitk_fused.so，单核完成
split-K 分段 + 固定顺序归约，消除独立 splitk_reduce_mk 发射（443 次/token）。
融合核与原两核路径逐位等价（相位1 同核算术 + 末块 z=0..S-1 固定顺序归约）。
任何失败一律回退原 split-K 或 vLLM GEMM，语义不回退冲突。
开关：Q4_GEMV_SPLITK=1 总开关；Q4_GEMV_SPLITK_FUSED=0 可关融合退回两核；
Q4_GEMV_SPLITK_SO 可显式指定库路径。
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
import vllm.envs as envs

_LIB: Any = None
_ENABLED = False
_FUSED_AVAILABLE = False
_INSTALLED = 0
_DISPATCHED = 0
_DISPATCHED_FUSED = 0
_FALLBACKS = 0


def _load_library():
    global _LIB, _FUSED_AVAILABLE
    if _LIB is not None:
        return _LIB
    base = Path(__file__).resolve().parent / "lib"
    fused_on = os.getenv("Q4_GEMV_SPLITK_FUSED", "0") != "0"
    candidates = []
    override = os.getenv("Q4_GEMV_SPLITK_SO")
    if override:
        candidates.append(Path(override))
    if fused_on:
        candidates.append(base / "libq4gemv_nt_splitk_fused.so")
    candidates.append(base / "libq4gemv_nt_splitk.so")
    lib = None
    for p in candidates:
        if p.exists():
            lib = ctypes.CDLL(str(p))
            break
    if lib is None:
        raise OSError("no split-K GEMV library found (fused or original)")
    lib.q4_gemv_splitk_plan.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.q4_gemv_splitk_plan.restype = ctypes.c_int
    lib.q4_gemv_bf16_nt_splitk.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.q4_gemv_bf16_nt_splitk.restype = ctypes.c_int
    if hasattr(lib, "q4_gemv_bf16_nt_splitk_fused"):
        lib.q4_gemv_bf16_nt_splitk_fused.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.q4_gemv_bf16_nt_splitk_fused.restype = ctypes.c_int
        _FUSED_AVAILABLE = True
    _LIB = lib
    return lib


class _SplitKGemvLinearMethod(UnquantizedLinearMethod):
    """Use preallocated split-K scratch for small BF16 batches, else vLLM GEMM."""

    def __init__(self, original: UnquantizedLinearMethod):
        # Preserve the backend chosen by vLLM at construction time.
        self._gemm_impl = original._gemm_impl
        self._scratch = None
        self._counter = None
        self._a_pad = None
        self._out_pad = None
        self._split = 0
        self._enabled = False

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        super().process_weights_after_loading(layer)
        weight = getattr(layer, "weight", None)
        if (
            weight is None or weight.device.type != "cuda"
            or weight.dtype != torch.bfloat16 or weight.ndim != 2
            or not weight.is_contiguous()
        ):
            return
        split, kper = ctypes.c_int(), ctypes.c_int()
        rc = _load_library().q4_gemv_splitk_plan(
            weight.shape[1], weight.shape[0],
            ctypes.byref(split), ctypes.byref(kper),
        )
        if rc != 0 or split.value < 1 or split.value > 16:
            return
        # Reserve the maximum decode batch before CUDA graph capture.
        self._scratch = torch.empty(
            (split.value * 16 * weight.shape[0],),
            dtype=torch.float32, device=weight.device,
        )
        # R09：融合核末块判定计数器（设备端 1×uint32，初值 0，核内自复位）。
        if _FUSED_AVAILABLE:
            self._counter = torch.zeros(1, dtype=torch.int32, device=weight.device)
        # R12：解码期固定行桶缓冲。核内模板按 rows 分桶（<=1/2/4/8/else16），
        # 若直接传真实 M，批组成一变累加顺序就变 → 逐位结果随并发改变。
        if os.getenv("Q4_GEMV_MBUCKET", "0") == "1":
            self._a_pad = torch.zeros(
                (16, int(weight.shape[1])), dtype=weight.dtype, device=weight.device)
            self._out_pad = torch.empty(
                (16, int(weight.shape[0])), dtype=weight.dtype, device=weight.device)
        self._split = split.value
        self._enabled = True

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        global _DISPATCHED, _DISPATCHED_FUSED, _FALLBACKS
        weight = getattr(layer, "weight", None)
        if (
            self._enabled and self._scratch is not None and bias is None
            and not envs.VLLM_BATCH_INVARIANT
            and weight is not None and x.device.type == "cuda"
            and x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16
            and x.ndim >= 2 and weight.ndim == 2
            and x.numel() // x.shape[-1] >= 1
            and (x.numel() // x.shape[-1] <= 16
                 or os.getenv("Q4_GEMV_SPLITK_PREFILL", "0") == "1")
            and x.shape[-1] == weight.shape[1]
            and x.is_contiguous() and weight.is_contiguous()
        ):
            k = int(weight.shape[1])
            n = int(weight.shape[0])
            m = int(x.numel() // k)
            out = torch.empty((*x.shape[:-1], n), dtype=x.dtype, device=x.device)
            stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
            use_fused = (_FUSED_AVAILABLE and self._counter is not None
                         and os.getenv("Q4_GEMV_SPLITK_FUSED", "0") != "0")
            # Keep per-row arithmetic identical across prefill and decode.
            # Reuse resident scratch sequentially on the current stream.
            if (m <= 16 and self._a_pad is not None
                    and os.getenv("Q4_GEMV_MBUCKET", "0") == "1"):
                bucket = int(self._a_pad.shape[0])
                self._a_pad[:m].copy_(x.reshape(m, k))
                if use_fused:
                    rc = _load_library().q4_gemv_bf16_nt_splitk_fused(
                        self._a_pad.data_ptr(), weight.data_ptr(),
                        self._out_pad.data_ptr(),
                        self._scratch.data_ptr(), self._counter.data_ptr(),
                        bucket, k, n, stream,
                    )
                    if rc == 0:
                        _DISPATCHED_FUSED += 1
                else:
                    rc = _load_library().q4_gemv_bf16_nt_splitk(
                        self._a_pad.data_ptr(), weight.data_ptr(),
                        self._out_pad.data_ptr(),
                        self._scratch.data_ptr(), bucket, k, n, stream,
                    )
                if rc == 0:
                    _DISPATCHED += 1
                    return self._out_pad[:m].view(*x.shape[:-1], n)
                _FALLBACKS += 1
                return super().apply(layer, x, bias)
            rc = 0
            for row_start in range(0, m, 16):
                rows = min(16, m - row_start)
                a_ptr = x.data_ptr() + row_start * k * x.element_size()
                c_ptr = out.data_ptr() + row_start * n * out.element_size()
                if use_fused:
                    rc = _load_library().q4_gemv_bf16_nt_splitk_fused(
                        a_ptr, weight.data_ptr(), c_ptr,
                        self._scratch.data_ptr(), self._counter.data_ptr(),
                        rows, k, n, stream,
                    )
                    if rc == 0:
                        _DISPATCHED_FUSED += 1
                else:
                    rc = _load_library().q4_gemv_bf16_nt_splitk(
                        a_ptr, weight.data_ptr(), c_ptr,
                        self._scratch.data_ptr(), rows, k, n, stream,
                    )
                if rc != 0:
                    break
            if rc == 0:
                _DISPATCHED += 1
                return out
        _FALLBACKS += 1
        return super().apply(layer, x, bias)


def enable_qwen4_exp_low_latency_gemm(module: nn.Module, dtype: torch.dtype) -> None:
    """Install the split-K GEMV method when explicitly enabled for gfx936."""
    global _ENABLED, _INSTALLED
    if _ENABLED or dtype != torch.bfloat16 or os.getenv("Q4_GEMV_SPLITK", "0") != "1":
        return
    try:
        _load_library()
    except OSError as exc:
        print(f"[Q4_SPLITK] disabled: library load failed: {exc}", flush=True)
        return
    for child in module.modules():
        if (
            isinstance(child, LinearBase)
            and type(child.quant_method) is UnquantizedLinearMethod
        ):
            child.quant_method = _SplitKGemvLinearMethod(child.quant_method)
            _INSTALLED += 1
    _ENABLED = True
    print(f"[Q4_SPLITK] enabled; wrapped_linear_methods={_INSTALLED} "
          f"fused={_FUSED_AVAILABLE}", flush=True)


def q4_splitk_stats() -> dict[str, int | bool]:
    return {"enabled": _ENABLED, "wrapped": _INSTALLED,
            "fused_available": _FUSED_AVAILABLE,
            "dispatched": _DISPATCHED, "dispatched_fused": _DISPATCHED_FUSED,
            "fallbacks": _FALLBACKS}