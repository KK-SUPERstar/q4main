"""moe_modular — Q4_MOE_B: gfx936 BF16 Fused MoE Engine (slot-flattened HIP kernels).

Hooks the modular experts path (TritonExpertsFL.apply via
fused_moe_utils.Q4_MOE_MODULAR_DISPATCH). Replaces the whole expert chain
(gate_up GEMM -> silu_and_mul -> down GEMM -> moe_sum) with two kernels:

  1. q4_mb_up       : H[s, N1] = bf16(x[m] . W13[eid_s]^T)   (one warp per row; N1=2*inter_part)
  2. q4_mb_down_sum : out[m, N2] = bf16( sum_j w[m,j] *
                         ( bf16(silu(g)*u) . W2[eid_{m*8+j}]^T ) )   (fused swiglu + combine)

Production contract (TP2, FlagGems backend, derived from vLLM source):
  w13_weight = [256, 2*256=512, 2048] bf16 contiguous  (intermediate_size_per_partition = 512//tp=256)
  w2_weight  = [256, 2048, 256] bf16 contiguous
  hidden     = [M, 2048] bf16 contiguous; topk_ids [M,8]; topk_weights [M,8] fp32
  kernel supports k2/inter in {256 (TP2), 512 (TP1)}; runtime log confirms exact shape/stride/dtype.

Slot s = m*topk + j. Semantics equivalent to the FlagGems path under gate policy V2
(fp32 accumulation, bf16 round at gate/up/down boundaries, combine accumulated in fp32).
Deterministic, no atomics, no shared-memory reduction in stage 2's dot (warp shuffles only).

Guard failures / exceptions return None -> untouched generic path. Env: Q4_MOE_B=1.
"""
from __future__ import annotations

import ctypes
import os
import sys

import torch

_LIB = None
_LIB_TRIED = False
_STATS = {"calls": 0, "dispatched": 0, "fallback": 0, "last_reason": "", "m_hist": {}}
_LOGGED = set()
_NOTED = set()


def _note(msg):
    import sys as _s
    k = str(msg)[:80]
    if k in _NOTED or len(_NOTED) >= 12:
        return
    _NOTED.add(k)
    _s.stderr.write("[q4moeb] " + k + "\n")
    _s.stderr.flush()


def _load():
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    here = os.path.dirname(os.path.abspath(__file__))
    here_real = os.path.dirname(os.path.realpath(__file__))
    cands = [os.environ.get("Q4_MOE_B_LIB", ""),
             os.path.join(here, "libq4moeb.so"),
             os.path.join(here_real, "libq4moeb.so")]
    seen = set()
    for p in cands:
        if not p or p in seen or not os.path.exists(p):
            continue
        seen.add(p)
        try:
            lib = ctypes.CDLL(p)
            P = ctypes.c_void_p
            lib.q4_mb_up.argtypes = [P, P, P, P, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_int, ctypes.c_int, P]
            lib.q4_mb_up.restype = ctypes.c_int
            lib.q4_mb_down_sum.argtypes = [P, P, P, P, P, ctypes.c_int, ctypes.c_int,
                                           ctypes.c_int, ctypes.c_int, ctypes.c_int, P]
            lib.q4_mb_down_sum.restype = ctypes.c_int
            _LIB = lib
            _note("lib loaded from %s" % p)
            return lib
        except OSError as e:
            _note("load_fail %s: %s" % (p, e))
    _note("no lib; tried=%s" % ",".join(c for c in cands if c))
    return None


def _stream(dev):
    try:
        return ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    except Exception:
        return None


def _dname(t):
    return str(getattr(t, "dtype", "")).replace("torch.", "")


def moe_modular_guard(hidden, w1, w2, topk_ids, topk_weights, activation, global_num_experts,
                      expert_map, apply_router_weight_on_input, quant_config=None,
                      extra_quant=False, bias_or_scale=False, clamp_limit=None,
                      expert_tokens_meta=None, fused_fn_ok=True):
    if not fused_fn_ok:
        return False, "lib_unavailable"
    try:
        if hidden.dim() != 2:
            return False, "x_rank"
        M, K = int(hidden.shape[0]), int(hidden.shape[1])
        if M < 1 or M > 4:
            return False, "tokens:%d(1..4)" % M
        if _dname(hidden) != "bfloat16" or not hidden.is_contiguous() or not hidden.is_cuda:
            return False, "x_dtype_contig_dev"
        if w1 is None or w2 is None or w1.dim() != 3 or w2.dim() != 3:
            return False, "w_rank"
        if _dname(w1) != "bfloat16" or _dname(w2) != "bfloat16":
            return False, "w_dtype"
        if not (w1.is_contiguous() and w2.is_contiguous()):
            return False, "w_contig"
        pool, n1, k = [int(v) for v in w1.shape]
        pool2, n2, k2 = [int(v) for v in w2.shape]
        if pool != pool2 or pool < 1:
            return False, "pool_mismatch"
        if n1 != 2 * k2 or n2 != k or k != K or k2 not in (256, 512):
            return False, "shape_mismatch w1=%s w2=%s x=%s" % (tuple(w1.shape), tuple(w2.shape), tuple(hidden.shape))
        if k % 8 or k2 % 8 or n2 % 8:
            return False, "align"
        # 16-byte (uint4) pointer alignment required by the vectorised loads
        for _t in (hidden, w1, w2):
            if int(_t.data_ptr()) % 16:
                return False, "ptr_align"
        gne = int(global_num_experts) if global_num_experts is not None else -1
        if gne not in (-1, pool):
            return False, "global_experts"
        if expert_map is not None and int(getattr(expert_map, "numel", lambda: 0)()) != 0:
            return False, "expert_map"
        if bool(apply_router_weight_on_input):
            return False, "apply_router_weight_on_input"
        act = getattr(activation, "value", str(activation))
        if str(act) != "silu":
            return False, "activation=%s" % act
        if quant_config is not None and (getattr(quant_config, "quant_dtype", None) is not None
                                         or getattr(quant_config, "weight_quant_dtype", None) is not None):
            return False, "quantized"
        if extra_quant:
            return False, "quant_flags"
        if bias_or_scale:
            return False, "bias_or_scale"
        if clamp_limit not in (None, 0, 0.0):
            return False, "clamp_limit"
        if expert_tokens_meta is not None:
            return False, "expert_tokens_meta"
        if topk_ids is None or topk_ids.dim() != 2 or int(topk_ids.shape[0]) != M or int(topk_ids.shape[1]) != 8:
            return False, "ids_shape"
        if topk_ids.dtype not in (torch.int32, torch.int64):
            return False, "ids_dtype=%s" % _dname(topk_ids)
        if topk_weights is None or int(topk_weights.numel()) != M * 8:
            return False, "weights_len"
        if topk_weights.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            return False, "weights_dtype=%s" % _dname(topk_weights)
        return True, "ok"
    except Exception as e:
        return False, "guard_exc:%s" % type(e).__name__


def moe_modular_attempt(hidden, w1, w2, topk_weights, topk_ids, activation=None,
                        global_num_experts=-1, expert_map=None,
                        apply_router_weight_on_input=False, quant_config=None,
                        extra_quant=False, bias_or_scale=False, clamp_limit=None,
                        expert_tokens_meta=None, **kw):
    _STATS["calls"] += 1
    if os.environ.get("Q4_MOE_B", "0") != "1":
        _note("env Q4_MOE_B!=1 (calls=%d)" % _STATS["calls"]) if _STATS["calls"] <= 2 else None
        return None
    lib = _load()
    ok, reason = moe_modular_guard(
        hidden, w1, w2, topk_ids, topk_weights, activation, global_num_experts,
        expert_map, apply_router_weight_on_input, quant_config=quant_config,
        extra_quant=extra_quant, bias_or_scale=bias_or_scale, clamp_limit=clamp_limit,
        expert_tokens_meta=expert_tokens_meta, fused_fn_ok=(lib is not None))
    if not ok:
        _STATS["fallback"] += 1
        _STATS["last_reason"] = "mod:" + reason
        _note("fallback mod:%s" % reason)
        return None
    try:
        M, K = int(hidden.shape[0]), int(hidden.shape[1])
        pool, n1, _ = [int(v) for v in w1.shape]
        n2, k2 = int(w2.shape[1]), int(w2.shape[2])
        k2v = k2
        TOPK = 8
        S = M * TOPK
        dev = hidden.device
        h = torch.empty((S, n1), dtype=torch.bfloat16, device=dev)
        out = torch.empty((M, n2), dtype=torch.bfloat16, device=dev)
        eids = topk_ids.reshape(-1)
        if eids.dtype != torch.int32:
            eids = eids.to(torch.int32)
        if not eids.is_contiguous():
            eids = eids.contiguous()
        tw = topk_weights.reshape(-1)
        if tw.dtype != torch.float32:
            tw = tw.to(torch.float32)
        if not tw.is_contiguous():
            tw = tw.contiguous()
        st = _stream(dev)
        rc1 = lib.q4_mb_up(w1.data_ptr(), hidden.data_ptr(), h.data_ptr(), eids.data_ptr(),
                           S, TOPK, n1, K, pool, st)
        if rc1 != 0:
            _STATS["fallback"] += 1
            _STATS["last_reason"] = "rc_up:%d" % rc1
            _note("rc_up:%d" % rc1)
            return None
        rc2 = lib.q4_mb_down_sum(h.data_ptr(), w2.data_ptr(), tw.data_ptr(),
                                 eids.data_ptr(), out.data_ptr(), M, TOPK, n2, k2v, pool, st)
        if rc2 != 0:
            _STATS["fallback"] += 1
            _STATS["last_reason"] = "rc_down:%d" % rc2
            _note("rc_down:%d" % rc2)
            return None
        _STATS["dispatched"] += 1
        _STATS["m_hist"][str(M)] = int(_STATS["m_hist"].get(str(M), 0)) + 1
        _STATS["last_reason"] = "mod:ok"
        if M not in _LOGGED:
            _LOGGED.add(M)
            sys.stderr.write(
                "[q4moeb] fused moe active M=%d pool=%d n1=%d n2=%d k2=%d "
                "w1=shape%s stride%s dtype=%s w2=stride%s stride%s dtype=%s x=shape%s stride%s dtype=%s "
                "ids=%s(%s) wt=%s(%s) dev=%s align16=%s\n" % (
                    M, pool, n1, n2, k2,
                    tuple(w1.shape), tuple(w1.stride()), _dname(w1),
                    tuple(w2.shape), tuple(w2.stride()), _dname(w2),
                    tuple(hidden.shape), tuple(hidden.stride()), _dname(hidden),
                    tuple(topk_ids.shape), _dname(topk_ids), tuple(topk_weights.shape), _dname(topk_weights),
                    str(dev), (int(w1.data_ptr()) % 16 == 0 and int(w2.data_ptr()) % 16 == 0
                               and int(hidden.data_ptr()) % 16 == 0)))
            sys.stderr.flush()
        return out
    except Exception as e:
        _STATS["fallback"] += 1
        _STATS["last_reason"] = "exc:%s:%s" % (type(e).__name__, e)
        _note("exc %s: %s" % (type(e).__name__, e))
        return None
