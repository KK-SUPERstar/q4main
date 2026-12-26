# SPDX-License-Identifier: Apache-2.0
"""Q4_HC_INJ_PACK candidate: pack HC injection into the hc_silu kernel.

Production GatedResidual._down_and_injection splits the packed down projection
[M, 272] into lora [M, 256] (stride 272) and injection [M, 4] (stride 272),
then launches hc_silu(lora).  The stride-272 injection slice is later copied
by HybridMoE.run() with .contiguous() (40 direct_copy kernels per target step).

This kernel keeps the exact hc_silu math for the lora part and writes the raw
bf16 injection logits (columns [lora_rank, lora_rank + hc_count)) into a
contiguous [M, hc_count] buffer in the same launch.  Values are bitwise copies
of the source columns, so downstream consumers see identical tensors while the
extra direct_copy kernel disappears.

Switch: Q4_HC_INJ_PACK=1 (default 0 keeps original split + hc_silu + copy).
Mutual exclusion / overlap: Q4_HC_SILU_EPI (already frozen) also returns a
contiguous injection buffer from its down+silu HIP epilogue; do not enable both
and do not sum their injection-copy savings.
"""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton
from vllm.platforms import current_platform


@triton.jit
def _hc_silu_inj_kernel(
    x_ptr,
    y_ptr,
    inj_ptr,
    stride_x,
    stride_y,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    INJ_OFF: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    BLOCK_SIZE: tl.constexpr = triton.next_power_of_2(DIM)
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < DIM
    inj_offs = tl.arange(0, HC_PAD)
    inj_mask = inj_offs < HC

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    x = tl.load(x_ptr + row * stride_x + offs, mask).to(tl.float32) / HC
    y = x * tl.sigmoid(x)
    inj = tl.load(x_ptr + row * stride_x + INJ_OFF + inj_offs, inj_mask)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offs, y, mask)
    tl.store(inj_ptr + row * HC + inj_offs, inj, inj_mask)


def hc_silu_pack_injection(
    down_full: torch.Tensor,
    lora_rank: int,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (hc_silu(lora) [M, lora_rank], injection [M, hc_count])."""
    num_tokens = down_full.shape[0]
    assert down_full.stride(1) == 1
    assert down_full.shape[1] >= lora_rank + hc_count
    lora = down_full[:, :lora_rank]
    y = lora.new_empty(lora.shape)
    inj = lora.new_empty((num_tokens, hc_count))
    _hc_silu_inj_kernel[(num_tokens,)](
        down_full,
        y,
        inj,
        down_full.stride(0),
        y.stride(0),
        DIM=lora_rank,
        HC=hc_count,
        INJ_OFF=lora_rank,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return y, inj