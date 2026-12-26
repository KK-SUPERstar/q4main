"""Q4_HEAD_ARGMAX_FUSED: lm_head GEMM + per-block argmax epilogue (Triton).

Independent switch Q4_HEAD_ARGMAX_FUSED=1 (default off). Shapes: bf16 contiguous
x [M,K=2048], weight [N=124160,K], M<=16. Returns (vals f32 [M], local_indices int64 [M])
with the same bf16-rounded logits as flag_gems/q4_head_fast linear and first-index
tie-break; caller still performs the existing TP all-gather reduction.
"""
import os
import torch
import triton
import triton.language as tl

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
    # match production linear output dtype (bf16) before argmax
    v = acc.to(tl.bfloat16).to(tl.float32)
    v = tl.where(offs_n[None, :] < N, v, -float("inf"))
    mx = tl.max(v, axis=1)
    ix = tl.argmax(v, axis=1, tie_break_left=True)
    opv = part_val_ptr + offs_m * pv0 + pid_n * pv1
    opi = part_idx_ptr + offs_m * pi0 + pid_n * pi1
    tl.store(opv, mx, mask=offs_m < M)
    tl.store(opi, pid_n * BN + ix, mask=offs_m < M)


@triton.jit
def _argmax_reduce_kernel(
    part_val_ptr, part_idx_ptr, out_val_ptr, out_idx_ptr, M, NB,
    pv0, pv1, pi0, pi1, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < NB
    v = tl.load(part_val_ptr + row * pv0 + offs * pv1, mask=mask, other=-float("inf"))
    i = tl.load(part_idx_ptr + row * pi0 + offs * pi1, mask=mask, other=0)
    mx = tl.max(v, axis=0)
    # first-index tie-break
    ii = tl.min(tl.where(v == mx, i, 2147483647), axis=0)
    tl.store(out_val_ptr + row, mx)
    tl.store(out_idx_ptr + row, ii)


def head_argmax(x: torch.Tensor, w: torch.Tensor):
    if not (
        x.is_cuda and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
        and x.ndim == 2 and x.shape[1] == _K and x.shape[0] <= 16
        and w.is_contiguous() and tuple(w.shape) == (_N, _K)
    ):
        return None
    M = x.shape[0]
    dev = x.device
    part_val = torch.empty((M, _NB), dtype=torch.float32, device=dev)
    part_idx = torch.empty((M, _NB), dtype=torch.int32, device=dev)
    grid = (triton.cdiv(M, _BM), triton.cdiv(_N, _BN))
    _head_argmax_kernel[grid](
        x, w, part_val, part_idx, M, _N, _K,
        x.stride(0), x.stride(1), w.stride(0), w.stride(1),
        part_val.stride(0), part_val.stride(1),
        part_idx.stride(0), part_idx.stride(1),
        BM=_BM, BN=_BN, BK=_BK, num_warps=4, num_stages=1,
    )
    out_val = torch.empty((M,), dtype=torch.float32, device=dev)
    out_idx = torch.empty((M,), dtype=torch.int64, device=dev)
    _argmax_reduce_kernel[(M,)](
        part_val, part_idx, out_val, out_idx, M, _NB,
        part_val.stride(0), part_val.stride(1),
        part_idx.stride(0), part_idx.stride(1),
        BLOCK=4096, num_warps=4, num_stages=1,
    )
    return out_val, out_idx


def install_top_tokens_patch():
    """Wire fused local argmax into LogitsProcessor.get_top_tokens.

    Requires Q4_HEAD_ARGMAX_FUSED=1. Any precondition miss or exception calls the
    original get_top_tokens (Q4_HEAD_FAST or stock path), so fallback is intact.
    """
    import vllm.model_executor.layers.logits_processor as lp
    cls = lp.LogitsProcessor
    if getattr(cls, "_q4_head_argmax_fused_patched", False):
        return
    orig = cls.get_top_tokens

    def get_top_tokens(self, lm_head, hidden_states, embedding_bias=None):
        if os.environ.get("Q4_HEAD_ARGMAX_FUSED", "0") == "1":
            try:
                w = getattr(lm_head, "weight", None)
                hd = getattr(self, "head_dtype", None)
                si = lm_head.shard_indices
                if (
                    embedding_bias is None
                    and getattr(self, "soft_cap", None) is None
                    and float(getattr(self, "scale", 1.0)) == 1.0
                    and hidden_states.dim() == 2
                    and hidden_states.dtype == torch.bfloat16
                    and hidden_states.is_contiguous()
                    and hidden_states.shape[1] == _K
                    and 0 < hidden_states.shape[0] <= 16
                    and (hd is None or hd == torch.bfloat16)
                    and w is not None and w.dtype == torch.bfloat16 and w.is_contiguous()
                    and tuple(w.shape) == (_N, _K)
                    and int(getattr(si, "num_org_vocab_padding", 1)) == 0
                ):
                    res = head_argmax(hidden_states, w)
                    if res is not None:
                        vals, inds = res
                        gi = inds + int(si.org_vocab_start_index)
                        tp = int(lm_head.tp_size)
                        if tp == 1:
                            return gi
                        all_gather = getattr(lp, "tensor_model_parallel_all_gather")
                        pair = torch.stack([vals.float(), gi.float()], dim=-1)
                        gathered = all_gather(pair, dim=-1).view(hidden_states.shape[0], tp, 2)
                        mr = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
                        out = gathered[:, :, 1].gather(dim=-1, index=mr)
                        return out.squeeze(-1).to(torch.int64)
            except Exception:
                pass
        return orig(self, lm_head, hidden_states, embedding_bias)

    cls.get_top_tokens = get_top_tokens
    cls._q4_head_argmax_fused_patched = True
