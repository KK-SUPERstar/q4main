# SPDX-License-Identifier: Apache-2.0
"""Q4_MTP_DRAFT_WHOLE candidate: MTP draft whole-stage boundary fusion.

Independent switch Q4_MTP_DRAFT_WHOLE=1 (default 0). Any precondition or
runtime failure returns None and the caller falls back to the original path.

New kernels in this candidate (actual algorithmic fusion, not copy elision):
  1. mtp_dual_gemma_norm: fuses the two MTP preamble GemmaRMSNorm chains into
     ONE launch. Production GemmaRMSNorm falls back to ~11 torch kernels per
     call (bf16->f32, add, pow, mean, add, rsqrt, mul, mul, cast); the draft
     preamble executes it twice per draft call. Shapes: embed [M,2048] with
     weight [2048], hidden [M,8192] with weight [8192], M<=16, BF16.
  2. mtp_whole_top_tokens: composes a fused lm_head+argmax kernel (same
     BM16/BN32/BK256 algorithm as the frozen Q4_HEAD_ARGMAX_FUSED candidate)
     with a fused post-all-gather pair reduction kernel that returns int64
     tokens directly, removing stack/argmax/gather/cast kernels.
This candidate intentionally overlaps Q4_HEAD_ARGMAX_FUSED on the head+argmax
part (do not enable both and do not add their benefits). Its new benefit is the
whole draft preamble norm fusion plus the final pair-reduce/cast tail.
"""
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _mtp_dual_gemma_norm_kernel(
    xe_ptr, we_ptr, xh_ptr, wh_ptr, ye_ptr, yh_ptr,
    M,
    stride_xe, stride_ye, stride_xh, stride_yh,
    DE: tl.constexpr, DH: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_E: tl.constexpr, BLOCK_H: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < M:
        offs_e = tl.arange(0, BLOCK_E)
        mask_e = offs_e < DE
        if launch_pdl:
            tl.extra.cuda.gdc_wait()
        xe = tl.load(xe_ptr + pid * stride_xe + offs_e, mask=mask_e, other=0.0).to(tl.float32)
        we = tl.load(we_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)
        rrms_e = tl.rsqrt(tl.sum(xe * xe) / DE + EPS)
        ye = xe * rrms_e
        ye += ye * we
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(ye_ptr + pid * stride_ye + offs_e, ye, mask=mask_e)
    else:
        row_h = pid - M
        offs_h = tl.arange(0, BLOCK_H)
        mask_h = offs_h < DH
        if launch_pdl:
            tl.extra.cuda.gdc_wait()
        xh = tl.load(xh_ptr + row_h * stride_xh + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        wh = tl.load(wh_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        rrms_h = tl.rsqrt(tl.sum(xh * xh) / DH + EPS)
        yh = xh * rrms_h
        yh += yh * wh
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(yh_ptr + row_h * stride_yh + offs_h, yh, mask=mask_h)


def _pdl_enabled() -> bool:
    try:
        from vllm.platforms import current_platform
        return bool(current_platform.is_arch_support_pdl())
    except Exception:
        return False


def mtp_dual_gemma_norm(
    x_embed: torch.Tensor,
    w_embed: torch.Tensor,
    x_hidden: torch.Tensor,
    w_hidden: torch.Tensor,
    eps: float,
):
    """Fuse pre_fc_norm_embedding and pre_fc_norm_hidden into one launch.

    Returns (y_embed [M,2048], y_hidden [M,8192]) or None if unsupported.
    Outputs are views of one contiguous BF16 allocation.
    """
    if not (
        x_embed.is_cuda and x_hidden.is_cuda
        and x_embed.dtype == torch.bfloat16 and x_hidden.dtype == torch.bfloat16
        and w_embed.dtype == torch.bfloat16 and w_hidden.dtype == torch.bfloat16
        and x_embed.dim() == 2 and x_hidden.dim() == 2
        and x_embed.shape[1] == 2048 and x_hidden.shape[1] == 8192
        and x_embed.shape[0] == x_hidden.shape[0]
        and 0 < x_embed.shape[0] <= 16
        and x_embed.stride(1) == 1 and x_hidden.stride(1) == 1
        and w_embed.is_contiguous() and w_hidden.is_contiguous()
        and w_embed.numel() == 2048 and w_hidden.numel() == 8192
    ):
        return None
    M = int(x_embed.shape[0])
    out = torch.empty((M * 5, 2048), dtype=torch.bfloat16, device=x_embed.device)
    y_embed = out[:M]
    y_hidden = out[M:].view(M, 8192)
    _mtp_dual_gemma_norm_kernel[(2 * M,)](
        x_embed, w_embed, x_hidden, w_hidden, y_embed, y_hidden,
        M,
        x_embed.stride(0), y_embed.stride(0),
        x_hidden.stride(0), y_hidden.stride(0),
        DE=2048, DH=8192,
        EPS=float(eps),
        BLOCK_E=triton.next_power_of_2(2048),
        BLOCK_H=triton.next_power_of_2(8192),
        launch_pdl=_pdl_enabled(),
        num_warps=8,
        num_stages=1,
    )
    return y_embed, y_hidden


# ---- whole draft output chain: fused head+argmax -> fused pair reduce/cast ----
_N = 124160
_K = 2048
_BM, _BN, _BK = 16, 32, 256
_NB = (_N + _BN - 1) // _BN  # 3880


@triton.jit
def _head_argmax_kernel(
    inp_ptr, w_ptr, part_val_ptr, part_idx_ptr, M, N, K,
    si0, si1, sw0, sw1, pv0, pv1, pi0, pi1,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    ip = inp_ptr + (offs_m[:, None] * si0 + offs_k[None, :] * si1)
    wp = w_ptr + (offs_k[:, None] * sw1 + offs_n[None, :] * sw0)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        mk = offs_k < (K - k * BK)
        a = tl.load(ip, mask=(offs_m < M)[:, None] & mk[None, :], other=0.0)
        b = tl.load(wp, mask=mk[:, None] & (offs_n < N)[None, :], other=0.0)
        acc += tl.dot(a, b, allow_tf32=False)
        ip += BK * si1
        wp += BK * sw1
    v = acc.to(tl.bfloat16).to(tl.float32)
    v = tl.where(offs_n[None, :] < N, v, -float("inf"))
    mx = tl.max(v, axis=1)
    ix = tl.argmax(v, axis=1, tie_break_left=True)
    opv = part_val_ptr + offs_m * pv0 + pid_n * pv1
    opi = part_idx_ptr + offs_m * pi0 + pid_n * pi1
    tl.store(opv, mx, mask=offs_m < M)
    tl.store(opi, pid_n * BN + ix, mask=offs_m < M)


@triton.jit
def _argmax_reduce_pair_kernel(
    part_val_ptr, part_idx_ptr, pair_ptr, M, NB, vocab_start,
    pv0, pv1, pi0, pi1, pp0,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < NB
    v = tl.load(part_val_ptr + row * pv0 + offs * pv1, mask=mask, other=-float("inf"))
    i = tl.load(part_idx_ptr + row * pi0 + offs * pi1, mask=mask, other=0)
    mx = tl.max(v, axis=0)
    ii = tl.min(tl.where(v == mx, i, 2147483647), axis=0)
    tl.store(pair_ptr + row * pp0, mx)
    tl.store(pair_ptr + row * pp0 + 1, (ii + vocab_start).to(tl.float32))


@triton.jit
def _pair_reduce_to_int64_kernel(
    pair_ptr, out_ptr, TP,
    stride_pair,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < 2 * TP
    v = tl.load(pair_ptr + row * stride_pair + offs, mask=mask, other=-float("inf"))
    even = (offs % 2) == 0
    vals = tl.where(even, v, -float("inf"))
    mx = tl.max(vals, axis=0)
    cand = tl.where(even & (v == mx), offs // 2, 2147483647)
    rank = tl.min(cand, axis=0)
    idx = tl.load(pair_ptr + row * stride_pair + 2 * rank + 1)
    tl.store(out_ptr + row, idx.to(tl.int64))


def _head_argmax_pair(x: torch.Tensor, w: torch.Tensor, vocab_start: int):
    if not (
        x.is_cuda and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
        and x.ndim == 2 and x.shape[1] == _K and 0 < x.shape[0] <= 16
        and w.is_contiguous() and tuple(w.shape) == (_N, _K)
    ):
        return None
    M = int(x.shape[0])
    dev = x.device
    part_val = torch.empty((M, _NB), dtype=torch.float32, device=dev)
    part_idx = torch.empty((M, _NB), dtype=torch.int32, device=dev)
    pair = torch.empty((M, 2), dtype=torch.float32, device=dev)
    grid = (triton.cdiv(M, _BM), triton.cdiv(_N, _BN))
    _head_argmax_kernel[grid](
        x, w, part_val, part_idx, M, _N, _K,
        x.stride(0), x.stride(1), w.stride(0), w.stride(1),
        part_val.stride(0), part_val.stride(1),
        part_idx.stride(0), part_idx.stride(1),
        BM=_BM, BN=_BN, BK=_BK, num_warps=4, num_stages=1,
    )
    _argmax_reduce_pair_kernel[(M,)](
        part_val, part_idx, pair, M, _NB, int(vocab_start),
        part_val.stride(0), part_val.stride(1),
        part_idx.stride(0), part_idx.stride(1),
        pair.stride(0),
        BLOCK=4096, num_warps=4, num_stages=1,
    )
    return pair


def pair_reduce_to_int64(gathered: torch.Tensor, tp_size: int):
    M = int(gathered.shape[0])
    out = torch.empty((M,), dtype=torch.int64, device=gathered.device)
    _pair_reduce_to_int64_kernel[(M,)](
        gathered, out, int(tp_size),
        gathered.stride(0),
        BLOCK=32, num_warps=1, num_stages=1,
    )
    return out


def mtp_whole_top_tokens(lm_head, hidden_states, logits_processor, embedding_bias=None):
    """Whole draft output chain: local head argmax -> TP pair gather -> int64.

    Returns None if any precondition fails; caller must fall back.
    """
    if embedding_bias is not None:
        return None
    if getattr(logits_processor, "soft_cap", None) is not None:
        return None
    if float(getattr(logits_processor, "scale", 1.0)) != 1.0:
        return None
    hd = getattr(logits_processor, "head_dtype", None)
    if hd is not None and hd != torch.bfloat16:
        return None
    if not (
        hidden_states.dim() == 2 and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_contiguous() and hidden_states.shape[1] == _K
        and 0 < hidden_states.shape[0] <= 16
    ):
        return None
    w = getattr(lm_head, "weight", None)
    if w is None or not w.is_contiguous() or w.dtype != torch.bfloat16:
        return None
    if tuple(w.shape) != (_N, _K):
        return None
    si = lm_head.shard_indices
    if int(getattr(si, "num_org_vocab_padding", 1)) != 0:
        return None
    tp = int(getattr(lm_head, "tp_size", 1))
    pair = _head_argmax_pair(hidden_states, w, int(si.org_vocab_start_index))
    if pair is None:
        return None
    if tp == 1:
        return pair_reduce_to_int64(pair, 1)
    from vllm.distributed import tensor_model_parallel_all_gather
    gathered = tensor_model_parallel_all_gather(pair, dim=-1)
    return pair_reduce_to_int64(gathered, tp)


def enabled() -> bool:
    return os.environ.get("Q4_MTP_DRAFT_WHOLE", "0").strip() == "1"
