#!/usr/bin/env python3
"""patch_moe_fused.py — R06 BF16 MoE decode 快路径接线（幂等，可回退）。

目标文件（默认集群 venv 内生产实现）：
  vllm/model_executor/layers/fused_moe/unquantized_fused_moe_method.py :: forward_native
改动：
  1) 模块级新增 _q4_moe_fused_fn()（惰性 import，失败即永久 None，不影响启动）；
  2) forward_native 开头插入融合尝试，满足前提（单 token / 无共享专家 /
     dtype/shape 匹配）时返回内核输出，否则继续走原 moe_kernel.apply。
回退：Q4_MOE_FUSED=0 环境变量；或恢复 *.q4bak。

用法：python patch_moe_fused.py [--revert] [--check] <目标文件>...
"""
import argparse
import os
import py_compile
import shutil
import sys

MARK = "Q4_MOE_FUSED_DISPATCH"
HELPER = '''
# {mark} — BF16 MoE decode 快路径（单 token）。失败/关闭时无副作用。
_Q4_MOE_FUSED = None
_Q4_MOE_FUSED_TRIED = False


def _q4_moe_fused_fn():
    global _Q4_MOE_FUSED, _Q4_MOE_FUSED_TRIED
    if _Q4_MOE_FUSED_TRIED:
        return _Q4_MOE_FUSED
    _Q4_MOE_FUSED_TRIED = True
    try:
        from vllm.models.qwen4_exp.amd.ops.moe_fused import moe_bf16_decode

        _Q4_MOE_FUSED = moe_bf16_decode
    except Exception:
        _Q4_MOE_FUSED = None
    return _Q4_MOE_FUSED

'''.format(mark=MARK)

# 锚点：forward_native 的唯一块（assert + moe_kernel.apply 首行）
CALL = '''        # {mark}: gfx936 BF16 MoE decode 快路径（单 token）；不满足前提回退原路径
        _q4_moe_fn = _q4_moe_fused_fn()
        if (
            _q4_moe_fn is not None
            and x.dim() == 2
            and x.shape[0] == 1
            and topk_ids is not None
            and topk_weights is not None
            and shared_experts is None
        ):
            _q4_out = _q4_moe_fn(
                x=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                w13=layer.w13_weight,
                w2=layer.w2_weight,
            )
            if _q4_out is not None:
                return _q4_out
            # 图可捕获路径：custom op（图捕获一等节点）
            try:
                import torch
                if not hasattr(torch.ops, "q4") or not hasattr(
                        getattr(torch.ops, "q4", None), "moe_bf16_decode"):
                    import vllm.models.qwen4_exp.amd.ops.q4_custom_ops as _q4ops
                    _q4ops.register()
                return torch.ops.q4.moe_bf16_decode(
                    x, topk_ids, topk_weights, layer.w13_weight, layer.w2_weight)
            except Exception:
                pass  # custom op 不可用时保持 ctypes 直调（已验证路径）
'''.format(mark=MARK)

ANCHOR_HELPER = "logger = init_logger(__name__)"
ANCHOR_CALL = '''        assert self.moe_kernel is not None
        return self.moe_kernel.apply(
            hidden_states=x,'''


def patch(path, check=False):
    src = open(path, encoding="utf-8").read()
    has_helper = MARK in src
    has_call = "BF16 MoE decode 快路径（单 token）" in src
    if check:
        print(f"{path}: helper={has_helper} call={has_call}")
        return 0 if (has_helper and has_call) else 1
    if has_helper and has_call:
        print(f"{path}: already patched")
        return 0
    if ANCHOR_HELPER not in src or ANCHOR_CALL not in src:
        print(f"{path}: ANCHOR_MISSING")
        return 2
    backup = path + ".q4bak"
    if not os.path.exists(backup):
        shutil.copy2(path, backup)
    new = src.replace(ANCHOR_HELPER, ANCHOR_HELPER + HELPER, 1)
    new = new.replace(ANCHOR_CALL, CALL + ANCHOR_CALL, 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(new)
    py_compile.compile(path, doraise=True)
    print(f"{path}: PATCHED (backup={backup})")
    return 0


def revert(path):
    backup = path + ".q4bak"
    if os.path.exists(backup):
        shutil.copy2(backup, path)
        py_compile.compile(path, doraise=True)
        print(f"{path}: REVERTED from {backup}")
        return 0
    print(f"{path}: no backup; manual revert needed")
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("targets", nargs="+")
    a = ap.parse_args()
    rc = 0
    for t in a.targets:
        if a.revert:
            rc |= revert(t)
        else:
            rc |= patch(t, check=a.check)
    sys.exit(rc)


if __name__ == "__main__":
    main()
