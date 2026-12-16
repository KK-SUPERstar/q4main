"""The gfx936 FlagGems single-stage selection with fused QSA masking.

R26: for short contexts the per-row visible length is far smaller than the
padded score width (e.g. 2144 -> next_power_of_2 4096).  The adaptive kernel
picks the smallest power-of-two argsort tile that still covers every visible
column for that row, so short-context sorts run on 512/1024/2048 lanes instead
of always sorting 4096 lanes.  The original kernel is kept as the fallback
(rollback switch: Q4_QSA_SHORT_TOPK=0, or k > 512 / width >= 4096).
R32: adaptive num_warps defaults to 8 (Q4_QSA_SHORT_TOPK_WARPS override).
"""

from functools import lru_cache
import logging
import os

from flag_gems.ops.topk import HAS_TLE, argsort
import torch
import triton
import triton.language as tl


@triton.jit
def select_blocks(
    logits, visible, result,
    width: tl.constexpr, k: tl.constexpr, block: tl.constexpr,
    logit_stride: tl.constexpr, output_stride: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    length = tl.load(visible + row)
    score = tl.load(logits + row * logit_stride + col,
                    mask=(col < width) & (col < length), other=-3.4028234663852886e38)
    score = tl.where(col < width, score, -float("inf"))
    indices = tl.where(col < width, col, -2147483648)
    _, order = argsort(score, indices, dim=0, descending=True)
    tl.store(result + row * output_stride + col, order, col < k)


@triton.jit
def _select_blocks_tile(
    logits, result, row, length,
    width: tl.constexpr, k: tl.constexpr, block: tl.constexpr,
    logit_stride: tl.constexpr, output_stride: tl.constexpr,
):
    col = tl.arange(0, block)
    score = tl.load(logits + row * logit_stride + col,
                    mask=(col < width) & (col < length), other=-3.4028234663852886e38)
    score = tl.where(col < width, score, -float("inf"))
    indices = tl.where(col < width, col, -2147483648)
    _, order = argsort(score, indices, dim=0, descending=True)
    tl.store(result + row * output_stride + col, order, col < k)


@triton.jit
def select_blocks_adaptive(
    logits, visible, result,
    width: tl.constexpr, k: tl.constexpr,
    logit_stride: tl.constexpr, output_stride: tl.constexpr,
):
    row = tl.program_id(0)
    length = tl.load(visible + row)
    if length <= 512:
        _select_blocks_tile(logits, result, row, length, width, k, 512,
                            logit_stride, output_stride)
    elif length <= 1024:
        _select_blocks_tile(logits, result, row, length, width, k, 1024,
                            logit_stride, output_stride)
    elif length <= 2048:
        _select_blocks_tile(logits, result, row, length, width, k, 2048,
                            logit_stride, output_stride)
    else:
        _select_blocks_tile(logits, result, row, length, width, k, 4096,
                            logit_stride, output_stride)


@lru_cache(maxsize=32)
def _record_shape(rows, width, k):
    logging.getLogger(__name__).info(
        "QSA gfx936 sort candidate rows=%d width=%d k=%d", rows, width, k
    )


def qsa_select_blocks(logits, visible, output, k):
    rows, width = logits.shape
    if (
        not logits.is_cuda
        or not torch.version.hip
        or logits.dtype != torch.float32
        or visible.dtype != torch.int32
        or output.dtype != torch.int32
        or visible.shape != (rows,)
        or not visible.is_contiguous()
        or logits.stride(1) != 1
        or output.shape != (rows, k)
        or not output.is_contiguous()
        or not (1 <= rows <= 64 and 1 <= k <= width < 4096)
        or (HAS_TLE and width > 128 and k >= 8)
    ):
        return False

    _record_shape(rows, width, k)
    if k <= 512 and os.getenv("Q4_QSA_SHORT_TOPK", "1") != "0":
        # R32: num_warps=4 was fastest only for the <=1024-lane branches.
        # On gfx936 width=2112: 2048-lane branch w8 55.5us vs w4 76.4us;
        # >2048 branch w8 139.3us vs w4 173.6us (old w16 fallback 132.4us).
        warps = int(os.getenv("Q4_QSA_SHORT_TOPK_WARPS", "8"))
        warps = max(1, min(32, warps))
        select_blocks_adaptive[(rows,)](
            logits, visible, output, width, k,
            logits.stride(0), k,
            num_warps=warps,
        )
    else:
        select_blocks[(rows,)](
            logits, visible, output, width, k,
            triton.next_power_of_2(width), logits.stride(0), k,
            num_warps=16 if width == 2112 else 4,
        )
    return True