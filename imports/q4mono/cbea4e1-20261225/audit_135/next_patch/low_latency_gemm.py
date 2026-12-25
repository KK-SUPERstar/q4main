# SPDX-License-Identifier: Apache-2.0
"""Opt-in gfx936 split-K GEMV hook for Qwen4Exp BF16 decode.

R09（① reduce 融合）：默认加载融合库 libq4gemv_nt_splitk_fused.so，单核完成
split-K 分段 + 固定顺序归约，消除独立 splitk_reduce_mk 发射（443 次/token）。
融合核与原两核路径逐位等价（相位1 同核算术 + 末块 z=0..S-1 固定顺序归约）。
任何失败一律回退原 split-K 或 vLLM GEMM，语义不回退冲突。

R25：默认优先走按输出列分组并行归约的 fused_cg（每组独立 counter，组内末块
只归约本组列）；旧 fused 全局单 counter 路径保留，Q4_GEMV_SPLITK_CG=0 可退回。
开关：Q4_GEMV_SPLITK=1 总开关；Q4_GEMV_SPLITK_FUSED 默认 1（R25），设为 0 可关融合退回两核；
Q4_GEMV_SPLITK_CG=0 可退回原全局 counter 融合核；Q4_GEMV_SPLITK_SO 可显式指定库路径。
"""
from __future__ import annotations

import ctypes
import json
import os
import weakref
from pathlib import Path
from typing import Any

import torch
from torch import nn

from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
import vllm.envs as envs

_LIB: Any = None
_V5_LIB: Any = None
_ENABLED = False
_FUSED_AVAILABLE = False
_CG_AVAILABLE = False
_INSTALLED = 0
_DISPATCHED = 0
_DISPATCHED_FUSED = 0
_DISPATCHED_FUSED_CG = 0
_FALLBACKS = 0
_STATS_PATH = os.getenv("Q4_GEMV_STATS_FILE", "")
_STATS_CALLS = 0
_SHAPE_HIST = {}
_STATS_PATH_DEFAULT = os.path.join(os.environ.get("Q4_RUNS", ""), "q4_splitk_stats_%d.json" % os.getpid()) if os.environ.get("Q4_RUNS") else ""
# R14：安装作用域从「进程」改为「模型实例」。target 与 draft 各自安装，
# 已安装的实例幂等跳过，已包装的 Linear 不会被二次包装。
_INSTALLED_MODULES: "weakref.WeakSet" = weakref.WeakSet()
_INSTALLED_BY_TAG: dict[str, int] = {}


def _stats_maybe_export():
    global _STATS_CALLS
    _STATS_CALLS += 1
    path = _STATS_PATH or _STATS_PATH_DEFAULT
    if path and _STATS_CALLS % 64 == 0:
        try:
            with open(path, "w") as f:
                json.dump({"dispatched": _DISPATCHED, "fused": _DISPATCHED_FUSED,
                           "dispatched_fused_cg": _DISPATCHED_FUSED_CG,
                           "fallbacks": _FALLBACKS, "calls": _STATS_CALLS,
                           "shapes": _SHAPE_HIST}, f)
        except OSError:
            pass


def _load_library():
    global _LIB, _FUSED_AVAILABLE, _CG_AVAILABLE
    if _LIB is not None:
        return _LIB
    base = Path(__file__).resolve().parent / "lib"
    fused_on = os.getenv("Q4_GEMV_SPLITK_FUSED", "1") != "0"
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
    if hasattr(lib, "q4_gemv_bf16_nt_splitk_fused_cg"):
        lib.q4_gemv_bf16_nt_splitk_fused_cg.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.q4_gemv_bf16_nt_splitk_fused_cg.restype = ctypes.c_int
        _CG_AVAILABLE = True
    _LIB = lib
    return lib


def _load_v5_library():
    global _V5_LIB
    if _V5_LIB is not None:
        return _V5_LIB
    base = Path(__file__).resolve().parent / "lib"
    p = Path(os.getenv("Q4_GEMV_V5_SO", str(base / "libq4gv5.so")))
    if not p.exists():
        raise OSError("no q4gv5 library at %s" % p)
    lib = ctypes.CDLL(str(p))
    lib.q4gv5_plan.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int,
                               ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    lib.q4gv5_plan.restype = ctypes.c_int
    lib.q4gv5_fused.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                ctypes.c_void_p, ctypes.c_void_p,
                                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.q4gv5_fused.restype = ctypes.c_int
    _V5_LIB = lib
    return lib


class _SplitKGemvLinearMethod(UnquantizedLinearMethod):
    """Use preallocated split-K scratch for small BF16 batches, else vLLM GEMM."""

    def __init__(self, original: UnquantizedLinearMethod):
        # Preserve the backend chosen by vLLM at construction time.
        self._gemm_impl = original._gemm_impl
        self._scratch = None
        self._counter = None
        self._counters = None
        self._split = 0
        self._v5 = False
        self._v5_split = 0
        self._v5_counters = None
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
        if _CG_AVAILABLE:
            # R25 候选A：每个输出列组(8列)一个 uint32 counter，核内自复位。
            self._counters = torch.zeros(
                (weight.shape[0] + 7) // 8, dtype=torch.int32, device=weight.device,
            )
        self._split = split.value
        if os.getenv("Q4_GEMV_V5", "0") == "1":
            try:
                vlib = _load_v5_library()
                sv, kpe = ctypes.c_int(), ctypes.c_int()
                rc5 = vlib.q4gv5_plan(weight.shape[1], weight.shape[0], 1,
                                      ctypes.byref(sv), ctypes.byref(kpe))
                if rc5 != 0 or sv.value < 1 or sv.value > 8:
                    raise RuntimeError("q4gv5_plan rc=%d split=%d" % (rc5, sv.value))
                if sv.value * 16 * weight.shape[0] > self._scratch.numel():
                    self._scratch = torch.empty(
                        (sv.value * 16 * weight.shape[0],), dtype=torch.float32,
                        device=weight.device)
                self._v5_counters = torch.zeros(
                    (weight.shape[0] + 7) // 8, dtype=torch.int32, device=weight.device)
                self._v5_split = sv.value
                self._v5 = True
            except Exception as exc:
                print("[Q4_V5] disabled for layer n=%d k=%d: %s" % (
                    weight.shape[0], weight.shape[1], exc), flush=True)
        self._enabled = True

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        global _DISPATCHED, _DISPATCHED_FUSED, _DISPATCHED_FUSED_CG, _FALLBACKS
        _stats_maybe_export()
        weight = getattr(layer, "weight", None)
        if (
            self._enabled and self._scratch is not None and bias is None
            and not envs.VLLM_BATCH_INVARIANT
            and weight is not None and x.device.type == "cuda"
            and x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16
            and x.ndim >= 2 and weight.ndim == 2
            and x.numel() // x.shape[-1] >= 1
            and (
                x.numel() // x.shape[-1] <= 16
                or (
                    os.getenv("Q4_GEMV_SPLITK_PREFILL", "0") == "1"
                    and (
                        int(os.getenv("Q4_GEMV_SPLITK_MAX_M", "0") or "0") <= 0
                        or x.numel() // x.shape[-1]
                        <= int(os.getenv("Q4_GEMV_SPLITK_MAX_M", "0") or "0")
                    )
                )
            )
            and x.shape[-1] == weight.shape[1]
            and x.is_contiguous() and weight.is_contiguous()
        ):
            k = int(weight.shape[1])
            n = int(weight.shape[0])
            m = int(x.numel() // k)
            out = torch.empty((*x.shape[:-1], n), dtype=x.dtype, device=x.device)
            stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
            use_fused = (_FUSED_AVAILABLE and self._counter is not None
                         and os.getenv("Q4_GEMV_SPLITK_FUSED", "1") != "0")
            use_cg = (use_fused and _CG_AVAILABLE and self._counters is not None
                      and os.getenv("Q4_GEMV_SPLITK_CG", "1") != "0")
            # Keep per-row arithmetic identical across prefill and decode.
            # Reuse resident scratch sequentially on the current stream.
            rc = 0
            if self._v5 and self._v5_counters is not None and m <= 16:
                cfg5 = int(os.getenv("Q4_GEMV_V5_CFG", "0") or "0")
                rc = _load_v5_library().q4gv5_fused(
                    x.data_ptr(), weight.data_ptr(), out.data_ptr(),
                    self._scratch.data_ptr(), self._v5_counters.data_ptr(),
                    m, k, n, cfg5, self._v5_split, 0, stream)
                if rc != 0:
                    raise RuntimeError("q4gv5_fused rc=%d m=%d k=%d n=%d" % (rc, m, k, n))
                rc = 0
                row_start = m
            for row_start in (range(m, m, 16) if (self._v5 and m <= 16) else range(0, m, 16)):
                rows = min(16, m - row_start)
                a_ptr = x.data_ptr() + row_start * k * x.element_size()
                c_ptr = out.data_ptr() + row_start * n * out.element_size()
                if use_cg:
                    rc = _load_library().q4_gemv_bf16_nt_splitk_fused_cg(
                        a_ptr, weight.data_ptr(), c_ptr,
                        self._scratch.data_ptr(), self._counters.data_ptr(),
                        rows, k, n, stream,
                    )
                    if rc == 0:
                        _DISPATCHED_FUSED += 1
                        _DISPATCHED_FUSED_CG += 1
                elif use_fused:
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
                _k = "%d,%d,%d" % (m, k, n)
                _SHAPE_HIST[_k] = _SHAPE_HIST.get(_k, 0) + 1
                return out
        _FALLBACKS += 1
        return super().apply(layer, x, bias)


def enable_qwen4_exp_low_latency_gemm(
    module: nn.Module, dtype: torch.dtype, tag: str = "model"
) -> None:
    """Install the split-K GEMV method when explicitly enabled for gfx936.

    R14：按模型实例安装。同一进程内 target 与 draft 是两个不同的模块树，
    必须各自安装；重复调用同一实例直接返回（幂等）。
    """
    global _ENABLED, _INSTALLED
    if dtype != torch.bfloat16 or os.getenv("Q4_GEMV_SPLITK", "0") != "1":
        return
    try:
        if module in _INSTALLED_MODULES:
            print(f"[Q4_SPLITK] skip tag={tag} (already installed)", flush=True)
            return
    except TypeError:  # 不可弱引用的模块：退化为不去重
        pass
    try:
        _load_library()
    except OSError as exc:
        print(f"[Q4_SPLITK] disabled: library load failed: {exc}", flush=True)
        return
    newly = 0
    for child in module.modules():
        if (
            isinstance(child, LinearBase)
            and type(child.quant_method) is UnquantizedLinearMethod
        ):
            child.quant_method = _SplitKGemvLinearMethod(child.quant_method)
            newly += 1
    try:
        _INSTALLED_MODULES.add(module)
    except TypeError:
        pass
    _INSTALLED += newly
    _INSTALLED_BY_TAG[tag] = _INSTALLED_BY_TAG.get(tag, 0) + newly
    _ENABLED = True
    print(f"[Q4_SPLITK] installed tag={tag} newly_wrapped={newly} "
          f"total={_INSTALLED} by_tag={_INSTALLED_BY_TAG} "
          f"fused={_FUSED_AVAILABLE}", flush=True)


def q4_splitk_stats() -> dict[str, int | bool]:
    return {"enabled": _ENABLED, "wrapped": _INSTALLED,
            "by_tag": dict(_INSTALLED_BY_TAG),
            "fused_available": _FUSED_AVAILABLE,
            "dispatched": _DISPATCHED, "dispatched_fused": _DISPATCHED_FUSED,
            "dispatched_fused_cg": _DISPATCHED_FUSED_CG,
            "fallbacks": _FALLBACKS}