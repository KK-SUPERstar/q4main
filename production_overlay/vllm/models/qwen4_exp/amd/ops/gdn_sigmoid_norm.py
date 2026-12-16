"""gfx936/gfx928 GDN sigmoid RMSNorm，匹配 FlagGems FP32 运算口径。

R24（2026-12-16）：移除 ``x.shape[0] == 1`` 的 decode 单行限制。kernel 本来就按
``row = t*HEADS + h`` 展平、并用 z 的 stride(0)/stride(1) 定位门控，因此 MTP
verify 多行（M=k+1，单路 k=2 时 T<=3）与小并发可直接复用。

为避免在 prefill 长序列上替掉更成熟的 FlagGems kernel，默认只对
``T <= Q4_GDN_NORM_MAX_TOKENS``（默认 16）启用；设 0 表示不限行数，设 1 即
恢复 R24 前的旧行为。任何不满足前提的输入返回 None，由调用方落回 self.norm。

统计：Q4_GDN_NORM_STATS_FILE（可选 Q4_GDN_NORM_STATS_PER_PID=1 按 pid 分文件），
每 25 次调用节流落盘并在进程退出时强制写一次。
"""

from functools import lru_cache
import atexit
import json
import logging
import os

import torch
import triton
import triton.language as tl
from flag_gems.utils import tl_extra_shim

exp2 = tl_extra_shim.exp2


@triton.jit
def gated_norm_kernel(
    x, weight, z, output,
    HEADS: tl.constexpr, Z_TOKEN, Z_HEAD,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, 128)
    offset = row * 128 + col
    value = tl.load(x + offset).to(tl.float32)
    scale = tl.load(weight + col).to(tl.float32)
    # row = token * HEADS + head；Z_TOKEN/Z_HEAD 为 z 的真实 stride，
    # 因此 z 可以是带 padding 或切片得到的非连续视图（末维仍须连续）。
    gate_offset = (row // HEADS) * Z_TOKEN + (row % HEADS) * Z_HEAD + col
    gate = tl.load(z + gate_offset).to(tl.float32)
    variance = tl.sum(value * value, axis=0) / 128
    norm = 1.0 / tl.sqrt(variance + EPS)
    mask = 1.0 / (1.0 + exp2(-gate * 1.4426950408889634))
    tl.store(output + offset, ((value * norm) * scale) * mask)


@lru_cache(maxsize=16)
def _record_shape(tokens, heads):
    logging.getLogger(__name__).info(
        "GDN gfx sigmoid norm candidate tokens=%d heads=%d", tokens, heads
    )


_STATS = {
    "calls": 0,
    "dispatched": 0,
    "fallback": 0,
    "last_reason": "",
    "t_hist": {},
}
_STATS_ENV = "Q4_GDN_NORM_STATS_FILE"


def _dump(force: bool = False) -> None:
    path = os.environ.get(_STATS_ENV, "")
    if not path:
        return
    if os.environ.get("Q4_GDN_NORM_STATS_PER_PID", "") == "1":
        path = f"{path}.p{os.getpid()}"
    if not force and (_STATS["calls"] % 25) != 0:
        return
    try:
        with open(path, "w") as f:
            json.dump(_STATS, f, ensure_ascii=False)
    except Exception:
        pass


def _atexit_dump():
    _dump(force=True)


atexit.register(_atexit_dump)


def _max_tokens() -> int:
    try:
        return int(os.environ.get("Q4_GDN_NORM_MAX_TOKENS", "16"))
    except (TypeError, ValueError):
        return 16


def try_gdn_sigmoid_norm(x, z, norm):
    _STATS["calls"] += 1
    weight = getattr(norm, "weight", None)

    def _reject(reason):
        _STATS["fallback"] += 1
        _STATS["last_reason"] = reason
        _dump()
        return None

    if weight is None:
        return _reject("no_weight")
    if not (x.is_cuda and torch.version.hip):
        return _reject("not_hip_cuda")
    if x.dtype != torch.bfloat16:
        return _reject(f"x_dtype:{x.dtype}")
    if z is None or z.dtype != torch.bfloat16:
        return _reject("z_dtype")
    if weight.dtype not in (torch.bfloat16, torch.float32):
        return _reject("w_dtype")
    if x.ndim != 3 or tuple(x.shape[1:]) != (16, 128):
        return _reject(f"x_shape:{tuple(x.shape)}")
    tokens = int(x.shape[0])
    tmax = _max_tokens()
    if tmax > 0 and tokens > tmax:
        return _reject(f"tokens_over_cap:{tokens}>{tmax}")
    if tuple(z.shape) != tuple(x.shape):
        return _reject("z_shape_mismatch")
    if not x.is_contiguous():
        return _reject("x_not_contig")
    if z.stride(-1) != 1:
        return _reject("z_last_stride")
    if tuple(weight.shape) != (128,) or not weight.is_contiguous():
        return _reject("weight_shape")
    if getattr(norm, "activation", None) != "sigmoid":
        return _reject("activation")
    if not getattr(norm, "norm_before_gate", False):
        return _reject("norm_after_gate")
    if getattr(norm, "group_size", None) is not None:
        return _reject("group_norm")
    if getattr(norm, "bias", None) is not None:
        return _reject("bias")

    _record_shape(tokens, x.shape[1])
    output = torch.empty_like(x)
    try:
        gated_norm_kernel[(x.numel() // 128,)](
            x, weight, z, output, x.shape[1], z.stride(0), z.stride(1), norm.eps,
            num_warps=4, enable_fp_fusion=False,
        )
    except Exception as e:  # JIT/launch 失败不得打断推理，落回 RMSNormGated
        _STATS["fallback"] += 1
        _STATS["last_reason"] = f"launch_exc:{type(e).__name__}:{str(e)[:120]}"
        _dump(force=True)
        return None
    _STATS["dispatched"] += 1
    hist = _STATS["t_hist"]
    hist[str(tokens)] = int(hist.get(str(tokens), 0)) + 1
    _STATS["last_reason"] = "ok"
    _dump()
    return output
