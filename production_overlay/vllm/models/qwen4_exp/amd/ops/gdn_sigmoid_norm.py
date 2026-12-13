"""gfx936 GDN sigmoid RMSNorm matching the FlagGems FP32 operations."""

from functools import lru_cache
import logging

import torch
import triton
import triton.language as tl
from flag_gems.utils import tl_extra_shim

exp2 = tl_extra_shim.exp2


@triton.jit
def gated_norm_kernel(
    x, weight, z, output,
    HEADS: tl.constexpr, Z_TOKEN: tl.constexpr, Z_HEAD: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, 128)
    offset = row * 128 + col
    value = tl.load(x + offset).to(tl.float32)
    scale = tl.load(weight + col).to(tl.float32)
    gate_offset = (row // HEADS) * Z_TOKEN + (row % HEADS) * Z_HEAD + col
    gate = tl.load(z + gate_offset).to(tl.float32)
    variance = tl.sum(value * value, axis=0) / 128
    norm = 1.0 / tl.sqrt(variance + EPS)
    mask = 1.0 / (1.0 + exp2(-gate * 1.4426950408889634))
    tl.store(output + offset, ((value * norm) * scale) * mask)



@lru_cache(maxsize=16)
def _record_shape(tokens, heads):
    logging.getLogger(__name__).info(
        "GDN gfx936 sigmoid norm candidate tokens=%d heads=%d", tokens, heads
    )


def try_gdn_sigmoid_norm(x, z, norm):
    weight = norm.weight
    if (
        not x.is_cuda
        or not torch.version.hip
        or x.dtype != torch.bfloat16
        or z.dtype != torch.bfloat16
        or weight.dtype not in (torch.bfloat16, torch.float32)
        or x.ndim != 3
        or x.shape[1:] != (16, 128)
        or x.shape[0] != 1
        or z.shape != x.shape
        or not x.is_contiguous()
        or z.stride(-1) != 1
        or weight.shape != (128,)
        or not weight.is_contiguous()
        or norm.activation != "sigmoid"
        or not norm.norm_before_gate
        or norm.group_size is not None
        or norm.bias is not None
    ):
        return None
    _record_shape(x.shape[0], x.shape[1])
    output = torch.empty_like(x)
    gated_norm_kernel[(x.numel() // 128,)](
        x, weight, z, output, x.shape[1], z.stride(0), z.stride(1), norm.eps,
        num_warps=4, enable_fp_fusion=False,
    )
    return output
