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
        if x.dim() != 2:
            _STATS["last_reason"] = "x_rank"
            _STATS["fallback"] += 1
            return None
        M = int(x.shape[0])
        # R16: MTP verify 多 token(2~3) 支持。内核模板 Mâ{1,2,4,8} 无运行时 M，
        # Mâéåæ¶ä¸åæ´è¡¥é¶è¡ï¼per-token top-k è·¯ç±å±å¹³ä¸º M*8 ä¸å®¶æ§½ä½ï¼
        # æéè¡è¯»åæ°ä¸åï¼weight-stationaryï¼ï¼ä»å¤ç®¬è¡¥ä½ FMAã
        if M < 1 or M > 8:
            _STATS["last_reason"] = f"tokens:{M}(1..8)"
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
        if topk_ids.ndim == 1:
            if M != 1:
                _STATS["last_reason"] = "ids_shape"
                _STATS["fallback"] += 1
                return None
            ids2 = topk_ids.reshape(1, -1)
        elif topk_ids.ndim == 2 and int(topk_ids.shape[0]) == M:
            ids2 = topk_ids
        else:
            _STATS["last_reason"] = "ids_shape"
            _STATS["fallback"] += 1
            return None
        E = int(ids2.shape[1])
        if E != 8:
            _STATS["last_reason"] = "E_range"
            _STATS["fallback"] += 1
            return None
        if topk_weights.ndim not in (1, 2) or topk_weights.numel() != M * E:
            _STATS["last_reason"] = "w_len"
            _STATS["fallback"] += 1
            return None
        w = topk_weights.reshape(M, E).to(torch.float32).contiguous()
        m_pad = 1 if M == 1 else 2 if M == 2 else 4 if M <= 4 else 8
        if m_pad == M:
            xin = x
        else:
            xin = torch.zeros((m_pad, k), dtype=torch.bfloat16, device=x.device)
            xin[:M] = x
        ids = ids2.reshape(-1).to(torch.int32).contiguous()  # æ§½ä½ = m*E+j
        e_total = M * E
        h = torch.empty((e_total, m_pad, n1), dtype=torch.bfloat16, device=x.device)
        y = torch.empty((e_total, m_pad, n2), dtype=torch.bfloat16, device=x.device)
        st = _stream(x)
        rc1 = lib.q4_moe_grouped_bf16_indirect(
            w13.data_ptr(), xin.data_ptr(), h.data_ptr(), ids.data_ptr(),
            e_total, n1, k, m_pad, 1, pool, st)
        if rc1 != 0:
            _STATS["last_reason"] = f"rc_up:{rc1}"
            _STATS["fallback"] += 1
            return None
        rc2 = lib.q4_moe_down_swiglu_h(
            h.data_ptr(), w2.data_ptr(), y.data_ptr(), ids.data_ptr(),
            e_total, n2, k2, m_pad, 1, pool, st)
        if rc2 != 0:
            _STATS["last_reason"] = f"rc_down:{rc2}"
            _STATS["fallback"] += 1
            return None
        # combine: out[m] = Î£_j w[m,j] Â· y[m*E+j, m]ï¼fp32 ç´¯å ï¼ä¸ä¸æ¸¸ moe_kernel åå£å¾ï¼
        yv = y.reshape(e_total, m_pad, n2)
        outs = []
        for m in range(M):
            ym = yv[m * E:(m + 1) * E, m, :].to(torch.float32)
            outs.append(ym.mul(w[m].reshape(E, 1)).sum(0))
        out = torch.stack(outs).to(torch.bfloat16)  # [M, n2]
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


# ==== R20 runtime stats dump (q4main baseline, idempotent marker: _q4moe_dump) ====
def _q4moe_dump():
    p = os.environ.get("Q4_MOE_STATS_FILE", "")
    if not p:
        return
    try:
        import json as _json
        with open(p, "w") as _f:
            _json.dump(_q4_moe_fused_stats(), _f)
    except Exception:
        pass


def _q4moe_wrap(_fn):
    def _w(*a, **k):
        try:
            return _fn(*a, **k)
        finally:
            _q4moe_dump()
    return _w


for _nm in ("_q4_moe_fused_dispatch_impl", "_q4_moe_fused_fn"):
    _f = globals().get(_nm)
    if callable(_f):
        globals()[_nm] = _q4moe_wrap(_f)
# ==== end R20 ====


def moe_bf16_decode_m1(x, topk_ids, topk_weights, w13, w2):
    """R22: per-token M=1 分派（消除 R16 多 token 的 4x 冗余组合计算）。

    x: [M,K] bf16 contiguous；topk_ids: [M,E]（E==8，本地专家 id < pool）；
    topk_weights: [M,E]；w13: [pool, 2*K2, K] bf16；w2: [pool, K, K2] bf16。
    每个 token 单独以模板 M=1 发射 8 槽位（每槽只算 1 行），合并口径与
    moe_bf16_decode 一致：out[m] = Σ_j w[m,j] · y[j]（fp32 累加，bf16 输出）。
    任何前提不满足返回 None（调用方回退原有路径）。
    """
    _STATS["calls"] += 1
    lib = _load()
    if lib is None:
        _STATS["fallback"] += 1
        return None
    try:
        if x.dim() != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous():
            _STATS["last_reason"] = "x_dtype_contig"
            _STATS["fallback"] += 1
            return None
        M = int(x.shape[0])
        K = int(x.shape[1])
        if M < 1 or M > 8:
            _STATS["last_reason"] = f"tokens:{M}(1..8)"
            _STATS["fallback"] += 1
            return None
        if topk_ids.dim() != 2 or int(topk_ids.shape[0]) != M:
            _STATS["last_reason"] = "ids_shape"
            _STATS["fallback"] += 1
            return None
        E = int(topk_ids.shape[1])
        if E != 8:
            _STATS["last_reason"] = f"E_range:{E}"
            _STATS["fallback"] += 1
            return None
        if topk_weights.numel() != M * E:
            _STATS["last_reason"] = "w_len"
            _STATS["fallback"] += 1
            return None
        if w13.dim() != 3 or w2.dim() != 3:
            _STATS["last_reason"] = "w_rank"
            _STATS["fallback"] += 1
            return None
        if w13.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
            _STATS["last_reason"] = "w_dtype"
            _STATS["fallback"] += 1
            return None
        if not (w13.is_contiguous() and w2.is_contiguous()):
            _STATS["last_reason"] = "w_contig"
            _STATS["fallback"] += 1
            return None
        pool, n1, k = int(w13.shape[0]), int(w13.shape[1]), int(w13.shape[2])
        pool2, n2, k2 = int(w2.shape[0]), int(w2.shape[1]), int(w2.shape[2])
        if pool != pool2 or pool < 1:
            _STATS["last_reason"] = "pool_mismatch"
            _STATS["fallback"] += 1
            return None
        if n1 != 2 * k2 or n2 != k or k != K:
            _STATS["last_reason"] = "shape_mismatch"
            _STATS["fallback"] += 1
            return None
        if k % 8 != 0 or k2 % 8 != 0:
            _STATS["last_reason"] = "k_align"
            _STATS["fallback"] += 1
            return None
        w = topk_weights.reshape(M, E).to(torch.float32).contiguous()
        st = _stream(x)
        outs = []
        for m in range(M):
            xm = x[m:m + 1]                      # contiguous 行切片
            if not xm.is_contiguous():
                xm = xm.contiguous()
            ids_m = topk_ids[m].to(torch.int32).contiguous()
            h = torch.empty((E, 1, n1), dtype=torch.bfloat16, device=x.device)
            y = torch.empty((E, 1, n2), dtype=torch.bfloat16, device=x.device)
            rc1 = lib.q4_moe_grouped_bf16_indirect(
                w13.data_ptr(), xm.data_ptr(), h.data_ptr(), ids_m.data_ptr(),
                E, n1, k, 1, 1, pool, st)
            if rc1 != 0:
                _STATS["last_reason"] = f"rc_up:{rc1}"
                _STATS["fallback"] += 1
                return None
            rc2 = lib.q4_moe_down_swiglu_h(
                h.data_ptr(), w2.data_ptr(), y.data_ptr(), ids_m.data_ptr(),
                E, n2, k2, 1, 1, pool, st)
            if rc2 != 0:
                _STATS["last_reason"] = f"rc_down:{rc2}"
                _STATS["fallback"] += 1
                return None
            ym = y.reshape(E, n2).to(torch.float32)
            outs.append((ym * w[m].unsqueeze(1)).sum(0))
        out = torch.stack(outs).to(torch.bfloat16)
        _STATS["dispatched"] += 1
        return out
    except Exception as e:
        _STATS["last_reason"] = f"exc:{type(e).__name__}:{e}"
        _STATS["fallback"] += 1
        return None


# ==== end R22 m1 ====


# ==== R23_SLOTS: slot 直索引分派（固定 2 次 launch，无 m_pad 空算） ====
def _moe_bind_slots(lib):
    if getattr(lib, "_q4_slots_bound", False):
        return True
    up = getattr(lib, "q4_moe_slots_bf16_up", None)
    dn = getattr(lib, "q4_moe_slots_bf16_down", None)
    if up is None or dn is None:
        return False
    for f in (up, dn):
        f.restype = ctypes.c_int
        f.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
    lib._q4_slots_bound = True
    return True


def moe_bf16_decode_slots(x, topk_ids, topk_weights, w13, w2, rows=None):
    """R23: 展平槽位 s=m*E+j 直索引；H/Y 为 [M*E, N]，up/down 各 1 次 launch。

    rows: 内核行块参数（1 或 4）；None 时读 Q4_MOE_SLOT_ROWS，默认 4（gfx936/gfx906 实测）。
    任何前提不满足返回 None，由 best 回退 m1 / 原路径。
    """
    _STATS["calls"] += 1
    lib = _load()
    if lib is None or not _moe_bind_slots(lib):
        _STATS["fallback"] += 1
        _STATS["last_reason"] = "slots_unavailable"
        return None
    try:
        if rows is None:
            try:
                rows = int(os.environ.get("Q4_MOE_SLOT_ROWS", "4"))
            except ValueError:
                rows = 1
        if rows not in (1, 4):
            rows = 1
        if x.dim() != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous():
            _STATS["last_reason"] = "x_dtype_contig"
            _STATS["fallback"] += 1
            return None
        M = int(x.shape[0]); K = int(x.shape[1])
        if M < 1 or M > 8:
            _STATS["last_reason"] = f"tokens:{M}(1..8)"
            _STATS["fallback"] += 1
            return None
        if topk_ids.dim() != 2 or int(topk_ids.shape[0]) != M:
            _STATS["last_reason"] = "ids_shape"
            _STATS["fallback"] += 1
            return None
        E = int(topk_ids.shape[1])
        if E != 8 or topk_weights.numel() != M * E:
            _STATS["last_reason"] = "topk_e_or_wlen"
            _STATS["fallback"] += 1
            return None
        if w13.dim() != 3 or w2.dim() != 3:
            _STATS["last_reason"] = "w_rank"
            _STATS["fallback"] += 1
            return None
        if w13.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
            _STATS["last_reason"] = "w_dtype"
            _STATS["fallback"] += 1
            return None
        if not (w13.is_contiguous() and w2.is_contiguous()):
            _STATS["last_reason"] = "w_contig"
            _STATS["fallback"] += 1
            return None
        pool, n1, k = int(w13.shape[0]), int(w13.shape[1]), int(w13.shape[2])
        pool2, n2, k2 = int(w2.shape[0]), int(w2.shape[1]), int(w2.shape[2])
        if pool != pool2 or pool < 1 or n1 != 2 * k2 or n2 != k or k != K:
            _STATS["last_reason"] = "shape_mismatch"
            _STATS["fallback"] += 1
            return None
        if k % 8 != 0 or k2 % 8 != 0:
            _STATS["last_reason"] = "k_align"
            _STATS["fallback"] += 1
            return None

        S = M * E
        ids = topk_ids.reshape(-1).to(torch.int32).contiguous()
        w = topk_weights.reshape(M, E).to(torch.float32).contiguous()
        st = _stream(x)
        h = torch.empty((S, n1), dtype=torch.bfloat16, device=x.device)
        y = torch.empty((S, n2), dtype=torch.bfloat16, device=x.device)
        rc1 = lib.q4_moe_slots_bf16_up(
            w13.data_ptr(), x.data_ptr(), h.data_ptr(), ids.data_ptr(),
            S, E, n1, k, rows, pool, st)
        if rc1 != 0:
            _STATS["last_reason"] = f"rc_up:{rc1}"
            _STATS["fallback"] += 1
            return None
        rc2 = lib.q4_moe_slots_bf16_down(
            h.data_ptr(), w2.data_ptr(), y.data_ptr(), ids.data_ptr(),
            S, E, n2, k2, rows, pool, st)
        if rc2 != 0:
            _STATS["last_reason"] = f"rc_down:{rc2}"
            _STATS["fallback"] += 1
            return None
        yv = y.reshape(M, E, n2).to(torch.float32)
        out = (yv * w.unsqueeze(-1)).sum(1).to(torch.bfloat16)
        _STATS["dispatched"] += 1
        _STATS["slots"] = int(_STATS.get("slots", 0)) + 1
        return out
    except Exception as e:
        _STATS["last_reason"] = f"exc:{type(e).__name__}:{e}"
        _STATS["fallback"] += 1
        return None


def moe_bf16_decode_best(x, topk_ids, topk_weights, w13, w2):
    """R23 首选链：slots（2 launches）-> per-token m1 -> None。"""
    if os.environ.get("Q4_MOE_SLOTS", "1") == "1":
        out = moe_bf16_decode_slots(x, topk_ids, topk_weights, w13, w2)
        if out is not None:
            return out
    return moe_bf16_decode_m1(x, topk_ids, topk_weights, w13, w2)
# ==== end R23_SLOTS ====
