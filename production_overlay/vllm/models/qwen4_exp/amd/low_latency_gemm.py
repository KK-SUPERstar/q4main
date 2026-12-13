# SPDX-License-Identifier: Apache-2.0
"""Opt-in gfx936 split-K GEMV hook for Qwen4Exp BF16 decode."""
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
_INSTALLED = 0
_DISPATCHED = 0
_FALLBACKS = 0


def _load_library():
    global _LIB
    if _LIB is not None:
        return _LIB
    path = Path(__file__).resolve().parent / "lib" / "libq4gemv_nt_splitk.so"
    lib = ctypes.CDLL(str(path))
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
    _LIB = lib
    return lib


class _SplitKGemvLinearMethod(UnquantizedLinearMethod):
    """Use preallocated split-K scratch for small BF16 batches, else vLLM GEMM."""

    def __init__(self, original: UnquantizedLinearMethod):
        # Preserve the backend chosen by vLLM at construction time.
        self._gemm_impl = original._gemm_impl
        self._scratch = None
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
        self._split = split.value
        self._enabled = True

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        global _DISPATCHED, _FALLBACKS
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
            # Keep per-row arithmetic identical across prefill and decode.
            # Reuse resident scratch sequentially on the current stream.
            rc = 0
            for row_start in range(0, m, 16):
                rc = _load_library().q4_gemv_bf16_nt_splitk(
                    x.data_ptr() + row_start * k * x.element_size(),
                    weight.data_ptr(),
                    out.data_ptr() + row_start * n * out.element_size(),
                    self._scratch.data_ptr(), min(16, m-row_start), k, n, stream,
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
    print(f"[Q4_SPLITK] enabled; wrapped_linear_methods={_INSTALLED}", flush=True)


def q4_splitk_stats() -> dict[str, int | bool]:
    return {"enabled": _ENABLED, "wrapped": _INSTALLED,
            "dispatched": _DISPATCHED, "fallbacks": _FALLBACKS}
