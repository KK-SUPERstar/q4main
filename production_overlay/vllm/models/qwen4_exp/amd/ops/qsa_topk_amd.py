"""The gfx936 FlagGems single-stage selection with fused QSA masking."""

from functools import lru_cache
import logging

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
    select_blocks[(rows,)](
        logits, visible, output, width, k,
        triton.next_power_of_2(width), logits.stride(0), k,
        num_warps=16 if width == 2112 else 4,
    )
    return True
