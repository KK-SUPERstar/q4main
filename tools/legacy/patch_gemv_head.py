#!/usr/bin/env python3
"""patch_gemv_head.py — R06 通用 Decode GEMV 接 lm_head 快路径（幂等，可回退）。

目标文件：vllm/model_executor/layers/logits_processor.py :: LogitsProcessor._apply_head
改动：在 _apply_head 开头插入 NT 布局 GEMV 尝试（单 token / bf16 head /
      原生 [N,K] 权重），成功则返回内核输出，否则走原 quant_method.apply。
      TP gather 在外层 _gather_logits 保持不变（等价替换本地分片计算）。
回退：Q4_GEMV_FUSED=0 环境变量；或恢复 *.q4bak。
"""
import argparse
import os
import py_compile
import shutil
import sys

MARK = "Q4_GEMV_HEAD_DISPATCH"
HELPER = '''
# {mark} — gfx936 NT 布局 Decode GEMV 快路径（单 token）。失败/关闭时无副作用。
_Q4_GEMV_HEAD = None
_Q4_GEMV_HEAD_TRIED = False


def _q4_gemv_head_fn():
    global _Q4_GEMV_HEAD, _Q4_GEMV_HEAD_TRIED
    if _Q4_GEMV_HEAD_TRIED:
        return _Q4_GEMV_HEAD
    _Q4_GEMV_HEAD_TRIED = True
    try:
        from vllm.models.qwen4_exp.amd.ops.gemv_fused import gemv_bf16_nt

        _Q4_GEMV_HEAD = gemv_bf16_nt
    except Exception:
        _Q4_GEMV_HEAD = None
    return _Q4_GEMV_HEAD

'''.format(mark=MARK)

CALL = '''        # {mark}: gfx936 NT GEMV 快路径（单 token）；不满足前提回退原路径
        _q4_gv = _q4_gemv_head_fn()
        if (
            _q4_gv is not None
            and hidden_states.dim() == 2
            and hidden_states.shape[0] == 1
            and hidden_states.dtype == torch.bfloat16
            and (self.head_dtype is None or self.head_dtype == torch.bfloat16)
        ):
            _w = getattr(lm_head, "weight", None)
            if (
                _w is not None
                and _w.dim() == 2
                and _w.dtype == torch.bfloat16
                and _w.shape[1] == hidden_states.shape[1]
            ):
                _o = _q4_gv(hidden_states, _w, bias=embedding_bias)
                if _o is not None:
                    return _o
                # 图可捕获路径：custom op
                try:
                    import torch
                    if not hasattr(torch.ops, "q4") or not hasattr(
                            getattr(torch.ops, "q4", None), "gemv_bf16_nt"):
                        import vllm.models.qwen4_exp.amd.ops.q4_custom_ops as _q4ops
                        _q4ops.register()
                    return torch.ops.q4.gemv_bf16_nt(hidden_states, _w,
                                                    embedding_bias)
                except Exception:
                    pass
'''.format(mark=MARK)

ANCHOR_HELPER = "logger = init_logger(__name__)"
ANCHOR_CALL = '''        if self.head_dtype is None or self.head_dtype == hidden_states.dtype:
            return lm_head.quant_method.apply(
                lm_head, hidden_states, bias=embedding_bias
            )'''


def patch(path, check=False):
    src = open(path, encoding="utf-8").read()
    has_helper = MARK in src
    has_call = "gfx936 NT GEMV 快路径（单 token）" in src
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
