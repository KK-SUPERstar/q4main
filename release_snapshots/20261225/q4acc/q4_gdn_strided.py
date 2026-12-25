# SPDX-License-Identifier: Apache-2.0
#
# Q4 local modification: strided GDN decode/update path.
#
# This kernel is adapted from vLLM's vendored Flash Linear Attention
# implementation:
#   vllm/third_party/flash_linear_attention/ops/fused_sigmoid_gating.py
#
# Upstream copyright:
#   Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
#
# The original FLA code is licensed under the MIT License. This modified
# version accepts explicit token/head strides and can consume packed QKV and
# BA slices directly, avoiding per-layer contiguous/cat copies in the
# single-request MTP verify path. It intentionally supports only the non-KDA
# recurrent update used by the Qwen4 GDN decode path; unsupported shapes must
# use the upstream wrapper.

from __future__ import annotations

import os

import torch

from vllm.triton_utils import tl, triton


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "IS_CONTINUOUS_BATCHING": lambda args: args["ssm_state_indices"] is not None,
        "IS_SPEC_DECODING": lambda args: args["num_accepted_tokens"] is not None,
    }
)
@triton.jit(do_not_specialize=["N", "T"])
def q4_fused_sigmoid_gating_strided_kernel(
    A_log,
    a,
    b,
    dt_bias,
    beta,
    threshold,
    q,
    k,
    v,
    o,
    h0,
    ht,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    scale,
    N: tl.int64,
    T: tl.int64,
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    stride_q_tok,
    stride_q_head,
    stride_q_dim,
    stride_k_tok,
    stride_k_head,
    stride_k_dim,
    stride_v_tok,
    stride_v_head,
    stride_v_dim,
    stride_a_tok,
    stride_a_head,
    stride_b_tok,
    stride_b_head,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_indices_tok: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    INPLACE_FINAL_STATE: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    IS_SPEC_DECODING: tl.constexpr,
):
    i_k, i_v, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int64),
            tl.load(cu_seqlens + i_n + 1).to(tl.int64),
        )
        all_tokens = T
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
        all_tokens = B * T

    if T == 0:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    p_q = q + bos * stride_q_tok + i_h * stride_q_head + o_k * stride_q_dim
    p_k = k + bos * stride_k_tok + i_h * stride_k_head + o_k * stride_k_dim
    p_v = v + bos * stride_v_tok + i_hv * stride_v_head + o_v * stride_v_dim

    p_A_log = A_log + i_hv
    p_a = a + bos * stride_a_tok + i_hv * stride_a_head
    p_dt_bias = dt_bias + i_hv
    p_b = b + bos * stride_b_tok + i_hv * stride_b_head
    p_o = o + ((i_k * all_tokens + bos) * HV + i_hv) * V + o_v

    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    if USE_INITIAL_STATE:
        if IS_CONTINUOUS_BATCHING:
            if IS_SPEC_DECODING:
                i_t = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
            else:
                i_t = 0
            state_idx = tl.load(
                ssm_state_indices + i_n * stride_indices_seq + i_t
            ).to(tl.int64)
            if state_idx <= 0:
                return
            p_h0 = h0 + state_idx * stride_init_state_token
        else:
            p_h0 = h0 + bos * HV * V * K
        p_h0 = p_h0 + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    for i_t in range(0, T):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_b = tl.load(p_b).to(tl.float32)

        x = tl.load(p_a).to(tl.float32) + tl.load(p_dt_bias).to(tl.float32)
        softplus_x = tl.where(
            beta * x <= threshold,
            (1 / beta) * tl.log(1 + tl.exp(beta * x)),
            x,
        )
        b_g = -tl.exp(tl.load(p_A_log).to(tl.float32)) * softplus_x
        b_beta = tl.sigmoid(b_b.to(tl.float32))

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q) + 1e-6)
            b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k) + 1e-6)
        b_q = b_q * scale

        b_h *= tl.exp(b_g)
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= b_beta
        b_h += b_v[:, None] * b_k[None, :]
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        if INPLACE_FINAL_STATE:
            final_state_idx = tl.load(
                ssm_state_indices + i_n * stride_indices_seq + i_t
            ).to(tl.int64)
            if final_state_idx > 0:
                p_ht = ht + final_state_idx * stride_final_state_token
                p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
                tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)
        else:
            p_ht = ht + (bos + i_t) * stride_final_state_token
            p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)

        p_q += stride_q_tok
        p_k += stride_k_tok
        p_v += stride_v_tok
        p_b += stride_b_tok
        p_a += stride_a_tok
        p_o += HV * V


def supports_q4_gdn_strided_update(
    *,
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    initial_state: torch.Tensor | None,
    inplace_final_state: bool,
    cu_seqlens: torch.Tensor | None,
    ssm_state_indices: torch.Tensor | None,
    use_qk_l2norm_in_kernel: bool,
    is_kda: bool = False,
) -> bool:
    """Strict eligibility check for the Q4 strided MTP verify kernel.

    The caller must retain the original FLA path whenever this returns False.
    This function only checks metadata/layout; it never synchronizes device
    tensors such as cu_seqlens values.
    """
    if is_kda or not use_qk_l2norm_in_kernel:
        return False
    if not inplace_final_state or initial_state is None:
        return False
    if cu_seqlens is None or ssm_state_indices is None:
        return False
    if q.device.type != "cuda" or q.dtype != torch.bfloat16:
        return False
    if q.ndim == 4:
        if q.shape[0] != 1 or k.ndim != 4 or v.ndim != 4:
            return False
        q3, k3, v3 = q[0], k[0], v[0]
    else:
        q3, k3, v3 = q, k, v
    if q3.ndim != 3 or k3.ndim != 3 or v3.ndim != 3:
        return False
    if a.ndim != 2 or b.ndim != 2:
        return False

    t_q, h_q, k_dim = q3.shape
    t_k, h_k, k_dim_k = k3.shape
    t_v, h_v, v_dim = v3.shape
    if not (t_q == t_k == t_v == a.shape[0] == b.shape[0]):
        return False
    if k_dim != k_dim_k or k_dim not in (64, 128) or v_dim not in (64, 128):
        return False
    if h_v % h_q != 0 or h_k != h_q:
        return False
    if a.shape[1] != h_v or b.shape[1] != h_v:
        return False
    if dt_bias.shape != (h_v,) or A_log.shape != (h_v,):
        return False
    if initial_state.ndim != 4:
        return False
    if initial_state.shape[1:] != (h_v, v_dim, k_dim):
        return False

    for tensor, last_stride in (
        (q3, q3.stride(2)),
        (k3, k3.stride(2)),
        (v3, v3.stride(2)),
        (a, a.stride(1)),
        (b, b.stride(1)),
    ):
        if last_stride != 1:
            return False
    for tensor in (q3, k3, v3, a, b):
        if any(stride <= 0 for stride in tensor.stride()):
            return False
    if ssm_state_indices.ndim not in (1, 2):
        return False
    return True


def fused_sigmoid_gating_delta_rule_update_strided(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
):
    """Strided variant of the FLA sigmoid-gating delta-rule update."""
    if not supports_q4_gdn_strided_update(
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        initial_state=initial_state,
        inplace_final_state=inplace_final_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        is_kda=False,
    ):
        raise ValueError("unsupported layout for Q4 strided GDN update")

    if q.ndim == 4:
        q = q[0]
        k = k[0]
        v = v[0]

    T, H, K = q.shape
    HV, V = v.shape[1], v.shape[2]
    N = len(cu_seqlens) - 1
    BK = triton.next_power_of_2(K)
    BV = min(triton.next_power_of_2(V), 32)
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    assert NK == 1, "NK > 1 is not supported yet"
    num_stages = 3
    num_warps = 4

    if scale is None:
        scale = K**-0.5

    # Keep the upstream output shape [1, T, HV, V]; callers historically call
    # squeeze(0) after the FLA wrapper.
    o = q.new_empty((1, T, HV, V))
    final_state = initial_state

    stride_init_state_token = initial_state.stride(0)
    stride_final_state_token = final_state.stride(0)

    if ssm_state_indices.ndim == 1:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride(0), 1
    else:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride()

    grid = (NK, NV, N * HV)
    q4_fused_sigmoid_gating_strided_kernel[grid](
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        beta=beta,
        threshold=threshold,
        q=q,
        k=k,
        v=v,
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        scale=scale,
        N=N,
        T=T,
        B=1,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        stride_q_tok=q.stride(0),
        stride_q_head=q.stride(1),
        stride_q_dim=q.stride(2),
        stride_k_tok=k.stride(0),
        stride_k_head=k.stride(1),
        stride_k_dim=k.stride(2),
        stride_v_tok=v.stride(0),
        stride_v_head=v.stride(1),
        stride_v_dim=v.stride(2),
        stride_a_tok=a.stride(0),
        stride_a_head=a.stride(1),
        stride_b_tok=b.stride(0),
        stride_b_head=b.stride(1),
        stride_init_state_token=stride_init_state_token,
        stride_final_state_token=stride_final_state_token,
        stride_indices_seq=stride_indices_seq,
        stride_indices_tok=stride_indices_tok,
        INPLACE_FINAL_STATE=inplace_final_state,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return o, final_state


def prepare_spec_views(
    *,
    layer,
    mixed_qkv: torch.Tensor | None,
    a: torch.Tensor,
    b: torch.Tensor,
    initial_state: torch.Tensor,
    attn_metadata,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None,
):
    """Return strided Q/K/V views for the strict single-request K=2 path.

    Returns ``None`` for every unsupported shape so the generated model code
    can use the upstream contiguous/rearrange implementation.
    """
    if os.environ.get("Q4_GDN_STRIDED", "0") != "1":
        return None
    if num_accepted_tokens is None:
        return None
    if attn_metadata is None:
        return None
    if not (
        attn_metadata.num_prefills == 0
        and attn_metadata.num_decodes == 0
        and attn_metadata.num_spec_decodes == 1
    ):
        return None
    if mixed_qkv is None or mixed_qkv.ndim != 2 or mixed_qkv.shape[0] != 3:
        return None
    if getattr(layer, "gqa_interleaved_layout", False):
        return None

    q_dim = layer.key_dim // layer.tp_size
    k_dim = layer.key_dim // layer.tp_size
    v_dim = layer.value_dim // layer.tp_size
    if mixed_qkv.shape[1] != q_dim + k_dim + v_dim:
        return None

    q_flat = mixed_qkv[:, 0:q_dim]
    k_flat = mixed_qkv[:, q_dim : q_dim + k_dim]
    v_flat = mixed_qkv[:, q_dim + k_dim : q_dim + k_dim + v_dim]
    if q_flat.stride(-1) != 1 or k_flat.stride(-1) != 1 or v_flat.stride(-1) != 1:
        return None

    q = q_flat.view(3, -1, layer.head_k_dim).unsqueeze(0)
    k = k_flat.view(3, -1, layer.head_k_dim).unsqueeze(0)
    v = v_flat.view(3, -1, layer.head_v_dim).unsqueeze(0)

    if not supports_q4_gdn_strided_update(
        A_log=layer.A_log,
        a=a,
        b=b,
        dt_bias=layer.dt_bias,
        q=q,
        k=k,
        v=v,
        initial_state=initial_state,
        inplace_final_state=True,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=state_indices,
        use_qk_l2norm_in_kernel=True,
        is_kda=False,
    ):
        return None
    return q, k, v
