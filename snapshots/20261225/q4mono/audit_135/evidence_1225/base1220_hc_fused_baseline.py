# SPDX-License-Identifier: Apache-2.0
"""hc_fused.py — decode 路径 HC 融合入口（R08 修订：down 改 BLAS，逐位对齐参考）。

生产参考链（hyperconnection.mix）：
    down_and_injection = MergedColumnParallelLinear(xn)   # hipBLAS bf16 GEMM
    lora, injection, _ = split([256, 4, pad])
    lora = hc_silu(lora, hc)                              # 生产 silu(x/hc)
    gate = Linear(lora)
    block_input = hc_gate_mix(xn, gate)                   # fp32 (σ(g)·xn).mean

R07 旧实现用自研 HIP GEMV 做 down，存在两个致命问题（见 v2/v3 审查）：
    1) 几何：每 CTA 256 列，N=272 时仅 2 CTA / 136 有效线程，K=8192 串行
       → 单次 ~1071.8μs，整链回退到 ~10.6 tok/s（基线 ~46.9）。
    2) 数值：手写串行 fp32 FMA 的累加顺序与参考 hipBLAS 分块归约不同，
       M=2（MTP 验证步）下 1/544 元素差 1 ulp → 贪心翻一位 → 8/8 prompt 分叉。

R08 修订（本文件）：
    down  = F.linear(xn, w_down)        # 与参考同一 hipBLAS GEMM → 逐位一致
    out[:, :lora_rank] = hc_silu(...)   # 复用生产 hc_silu → 逐位一致
    injection / pad 直通（BLAS 输出切片）
    up    = q4_hc_up_gate_mix(...)      # 保留已验证 M=1/2 逐位一致的 HIP 融合
由此 down 的累加顺序与参考完全相同，消除 M=2 的 1-ulp 翻位；down 走 BLAS
铺满 GPU，消除 2-CTA 串行瓶颈。整链 token 身份与速度门禁据此构造性成立。

启用条件：M≤16（decode）、bf16、生产形状 HC=4/HD=2048/K=256/lora_rank=256。
不满足或任何失败一律返回 None，调用方走原 Triton 路径（语义不回退冲突）。
"""
import ctypes

from . import _libresolve
import os

import torch
from torch.nn import functional as F

from .hc import hc_silu


def _lr_note(name, reason):
    try:
        _libresolve.note_fail(name, reason)
    except Exception:
        pass


_LIB = None
_LIB_TRIED = False
_TP_CACHE = {}


def _load():
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    if _LIB is None:
        from . import _libresolve as _lr
        _lib = None
        for _src, so in _lr.candidates("libq4hc_gemv.so", "Q4_HC_GEMM_SO"):
            if not so or not os.path.exists(so):
                continue
            try:
                _lib = ctypes.CDLL(so)
                version = getattr(_lib, "q4_hc_candidate_abi_version", None)
                if version is None:
                    _lr.note_fail("libq4hc_gemv.so", f"{_src}:candidate_abi_missing")
                    continue
                version.restype = ctypes.c_int
                if version() != 2:
                    _lr.note_fail("libq4hc_gemv.so", f"{_src}:candidate_abi_mismatch")
                    continue
            except OSError as _e:
                _lr.note_fail("libq4hc_gemv.so", f"{_src}:{type(_e).__name__}")
                continue
            _lr.note("libq4hc_gemv.so", _src, so)
            break
        if _lib is None:
            _lr.note_fail("libq4hc_gemv.so", "no_candidate_loadable")
            return None
        lib = _lib
        lib.q4_hc_gemv_down_silu.restype = ctypes.c_int
        lib.q4_hc_gemv_down_silu.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.q4_hc_up_gate_mix.restype = ctypes.c_int
        lib.q4_hc_up_gate_mix.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
        ]
        _LIB = lib
    return _LIB


def _wt(w):
    """[N,K] 权重 -> 连续 [K,N] bf16，按张量缓存（权重静态，仅转置一次）。"""
    key = (w.data_ptr(), w.shape)
    hit = _TP_CACHE.get(key)
    if hit is None:
        hit = w.t().contiguous()
        _TP_CACHE[key] = hit
    return hit


def _stream(x):
    if not x.is_cuda or not torch.cuda.is_available():
        return None
    try:
        return ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
    except Exception:
        return None


def _enabled():
    from .q4_decode_dispatcher import switch_enabled
    return switch_enabled("hc_mix")


def hc_down_inject_silu(xn, w_down, hc, lora_rank, use_combine):
    """[M,2048]x[2048,N] -> [M,N]，前 lora_rank 列 silu(x/hc)，其余直通。
    use_combine=True 时 N = lora_rank + hc(+pad)；False 时 N = lora_rank。
    失败/不适用返回 None。"""
    if not _enabled() or xn.dtype != torch.bfloat16 or xn.dim() != 2:
        _lr_note("libq4hc_gemv.so", "guard_down_pre:enabled=%s,dtype=%s,dim=%s" % (_enabled(), xn.dtype, xn.dim()))
        return None
    M, K = xn.shape
    N = w_down.shape[0]
    if not xn.is_cuda or M > 16 or K != w_down.shape[1]:
        _lr_note("libq4hc_gemv.so", "guard_down_shape:is_cuda=%s,M=%s,K=%s,W1=%s" % (xn.is_cuda, M, K, w_down.shape[1]))
        return None
    if use_combine:
        if N < lora_rank + hc:
            _lr_note("libq4hc_gemv.so", "guard_down_n:N=%s,need>=%s" % (N, lora_rank + hc))
            return None
    elif N != lora_rank:
        _lr_note("libq4hc_gemv.so", "guard_down_n:N=%s,lora_rank=%s" % (N, lora_rank))
        return None
    # R08：down 用与参考完全相同的 hipBLAS GEMM（F.linear），保证累加顺序逐位一致，
    # 消除旧自研 GEMV 在 M=2 的 1-ulp 翻位；同时 BLAS 铺满 GPU，消除 2-CTA 串行瓶颈。
    down = F.linear(xn, w_down)  # [M,N] bf16，与 MergedColumnParallelLinear 参考逐位一致
    out = down.clone()
    out[:, :lora_rank] = hc_silu(down[:, :lora_rank], hc)  # 复用生产 silu，逐位一致
    # injection（lora_rank:lora_rank+hc）与 pad 列直通，与参考 split 语义一致
    return out


def hc_up_gate_mix(lora, w_up, xn, hc):
    """[M,256]x[256,8192] -> σ 加权 xn -> [M,2048]。"""
    if not _enabled() or lora.dtype != torch.bfloat16 or lora.dim() != 2:
        _lr_note("libq4hc_gemv.so", "guard_up_pre:enabled=%s,dtype=%s,dim=%s" % (_enabled(), lora.dtype, lora.dim()))
        return None
    M, K = lora.shape
    if (not lora.is_cuda or M > 16 or K != 256 or w_up.ndim != 2
            or w_up.shape[1] != K or xn.ndim != 2 or xn.shape != (M, w_up.shape[0])):
        _lr_note("libq4hc_gemv.so", "guard_up_shape:is_cuda=%s,M=%s,K=%s,W=%s,X=%s" %
                 (lora.is_cuda, M, K, tuple(w_up.shape), tuple(xn.shape)))
        return None
    hd = w_up.shape[0] // hc
    if hc != 4 or hd != 2048:
        _lr_note("libq4hc_gemv.so", "guard_up_hc:hc=%s,hd=%s" % (hc, hd))
        return None
    lib = _load()
    if lib is None:
        return None
    out = torch.empty((M, hd), dtype=torch.bfloat16, device=lora.device)
    st = _stream(lora)
    if st is None:
        return None
    rc = lib.q4_hc_up_gate_mix(
        ctypes.c_void_p(lora.data_ptr()),
        ctypes.c_void_p(_wt(w_up).data_ptr()),
        ctypes.c_void_p(xn.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        M, K, hc, hd, st,
    )
    if rc != 0:
        _lr_note("libq4hc_gemv.so", "kernel_rc=%s" % rc)
        return None
    return out


def hc_decode_fused(xn, w_down, w_up, hc, lora_rank, use_combine):
    """整链融合。返回 (block_input, injection) 或 None（整体回退）。"""
    fused_down = hc_down_inject_silu(xn, w_down, hc, lora_rank, use_combine)
    if fused_down is None:
        return None
    lora = fused_down[:, :lora_rank].contiguous()  # 行步长 272 的视图，须连续化
    injection = (
        fused_down[:, lora_rank:lora_rank + hc] if use_combine else None
    )
    bi = hc_up_gate_mix(lora, w_up, xn, hc)
    if bi is None:
        return None
    return bi, injection
