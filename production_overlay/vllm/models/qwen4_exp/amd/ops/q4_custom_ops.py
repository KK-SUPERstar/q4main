"""q4_custom_ops.py — Qwen4 内核 Custom Op 注册（Graph v3 接线前置）。

将 gfx936 自定义内核注册为 vLLM CustomOp（图捕获一等节点）：
  q4_moe_bf16_decode  — MoE 间接索引 decode（up_gate + down_swiglu_h + combine）
  q4_gemv_bf16_nt     — NT 布局 GEMV（lm_head 等）
  q4_gdn_conv_scan    — GDN conv+scan 融合

注册后：torch.compile / CUDA graph 可捕获（custom op 为黑盒节点）；
dispatch 通过 torch.ops.q4.* 调用（统一入口，可被静态执行计划引用）。

真机未验证：注册与调用链在 CPU 侧验证（import + 注册表 + 冒烟），
数值等价由各内核 CPU 差分覆盖。
"""

from __future__ import annotations

import torch

# 惰性加载（库缺失不阻塞注册表构建）
_LIB = None
_LIB_TRIED = False


def _lib():
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    import ctypes
    import os
    import torch.models.qwen4_exp.amd.ops.moe_fused as moe_fused
    import torch.models.qwen4_exp.amd.ops.gemv_fused as gemv_fused
    moe_fused._load()
    gemv_fused._load()
    _LIB = True
    return _LIB


def q4_moe_bf16_decode_op(x, topk_ids, topk_weights, w13, w2):
    from vllm.models.qwen4_exp.amd.ops.moe_fused import moe_bf16_decode
    out = moe_bf16_decode(x=x, topk_ids=topk_ids, topk_weights=topk_weights,
                         w13=w13, w2=w2)
    if out is None:
        out = _fallback_moe(x, topk_ids, topk_weights, w13, w2)
    return out


def _fallback_moe(x, topk_ids, topk_weights, w13, w2):
    raise RuntimeError("q4_moe_bf16_decode fallback required (see moe_fused)")


def q4_gemv_bf16_nt_op(x, weight, bias=None):
    from vllm.models.qwen4_exp.amd.ops.gemv_fused import gemv_bf16_nt
    out = gemv_bf16_nt(x, weight, bias=bias)
    if out is None:
        raise RuntimeError("q4_gemv_bf16_nt fallback required (see gemv_fused)")
    return out


def q4_gdn_conv_scan_op(*args, **kwargs):
    from vllm.models.qwen4_exp.amd.ops.gdn_fused import gdn_conv_scan_decode
    ok = gdn_conv_scan_decode(*args, **kwargs)
    if not ok:
        raise RuntimeError("q4_gdn_conv_scan fallback required (see gdn_fused)")
    return None


def register():
    """注册 torch.ops.q4.*（幂等，custom_op 装饰器方式）。"""
    if registered():
        return False
    try:
        import torch.library

        @torch.library.custom_op("q4::moe_bf16_decode", mutates_args=())
        def _moe_op(x: torch.Tensor, topk_ids: torch.Tensor,
                    topk_weights: torch.Tensor, w13: torch.Tensor,
                    w2: torch.Tensor) -> torch.Tensor:
            out = q4_moe_bf16_decode_op(x, topk_ids, topk_weights, w13, w2)
            if out is None:
                raise RuntimeError("q4_moe_bf16_decode: fallback required")
            return out

        @torch.library.custom_op("q4::gemv_bf16_nt", mutates_args=())
        def _gemv_op(x: torch.Tensor, weight: torch.Tensor,
                     bias: torch.Tensor | None = None) -> torch.Tensor:
            out = q4_gemv_bf16_nt_op(x, weight, bias)
            if out is None:
                raise RuntimeError("q4_gemv_bf16_nt: fallback required")
            return out

        @torch.library.custom_op("q4::gdn_conv_scan", mutates_args=())
        def _gdn_op(mixed_qkv: torch.Tensor, conv_state: torch.Tensor,
                    conv_w: torch.Tensor, conv_b: torch.Tensor, a: torch.Tensor,
                    b: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor,
                    ssm_state: torch.Tensor, out: torch.Tensor,
                    state_index: int, scale: float) -> None:
            q4_gdn_conv_scan_op(mixed_qkv=mixed_qkv, conv_state=conv_state,
                               conv_w=conv_w, conv_b=conv_b, a=a, b=b,
                               A_log=A_log, dt_bias=dt_bias, ssm_state=ssm_state,
                               out=out, state_index=state_index, scale=scale)
            return None

        return True
    except Exception as e:
        print(f"[q4_custom_ops] register skipped: {type(e).__name__}: {e}")
        return False

def registered():
    return hasattr(torch.ops, "q4") and hasattr(getattr(torch.ops, "q4", None),
                                                 "moe_bf16_decode")


if __name__ == "__main__":
    ok = register()
    print("register:", ok)
    print("registered:", registered())
    # 冒烟：注册表可见性
    try:
        print("ops:", [op for op in dir(torch.ops.q4) if not op.startswith("_")])
    except Exception as e:
        print("ops check:", e)
    raise SystemExit(0 if ok or registered() else 1)
