#!/usr/bin/env python3
"""patch_gdn_fused.py — 把 GDN conv+scan 融合接到生产 decode 快路径（幂等，可回退）。

目标文件（默认集群 venv 内生产实现）：
  vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py
改动：
  1) 模块级新增 _q4_gdn_fused_fn()（惰性 import，失败即永久 None，不影响启动）；
  2) _forward_core_decode_non_spec 里，在 causal_conv1d_update 之前插入融合尝试，
     成功则 return，失败（False）继续走原两条发射。
回退：Q4_GDN_FUSED=0 环境变量；或恢复 *.q4bak。

用法：python patch_gdn_fused.py [--revert] [--check] <目标文件>...
"""
import argparse
import os
import py_compile
import shutil
import sys

MARK = "Q4_GDN_FUSED_DISPATCH"
HELPER = '''
# {mark} — GDN conv+scan 融合接线（单 token decode）。失败/关闭时无副作用。
_Q4_GDN_FUSED = None
_Q4_GDN_FUSED_TRIED = False


def _q4_gdn_fused_fn():
    global _Q4_GDN_FUSED, _Q4_GDN_FUSED_TRIED
    if _Q4_GDN_FUSED_TRIED:
        return _Q4_GDN_FUSED
    _Q4_GDN_FUSED_TRIED = True
    try:
        from vllm.models.qwen4_exp.amd.ops.gdn_fused import gdn_conv_scan_decode

        _Q4_GDN_FUSED = gdn_conv_scan_decode
    except Exception:
        _Q4_GDN_FUSED = None
    return _Q4_GDN_FUSED

'''.format(mark=MARK)

CALL = '''        # {mark}: 融合 conv1d+scan（单 token）；False 时保底走下面两条发射
        _q4_fn = _q4_gdn_fused_fn()
        if _q4_fn is not None and num_actual_tokens == 1:
            _q4_idx = getattr(attn_metadata, "_q4_gdn_state_idx", None)
            if _q4_idx is None:
                _q4_idx = int(non_spec_state_indices_tensor[0])
                try:
                    attn_metadata._q4_gdn_state_idx = _q4_idx
                except Exception:
                    pass
            if _q4_fn(
                mixed_qkv=mixed_qkv,
                conv_state=conv_state,
                conv_w=conv_weights,
                conv_b=self.conv1d.bias,
                a=a,
                b=b,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                ssm_state=ssm_state,
                out=core_attn_out[:num_actual_tokens],
                state_index=_q4_idx,
                scale=self.head_k_dim**-0.5,
            ):
                return
'''.format(mark=MARK)

ANCHOR_HELPER = "logger = init_logger(__name__)"
ANCHOR_CALL = "        mixed_qkv_non_spec = causal_conv1d_update("


def patch(path, check=False):
    src = open(path, encoding="utf-8").read()
    has_helper = MARK + " — GDN conv+scan" in src
    has_call = "融合 conv1d+scan（单 token）" in src
    if check:
        print(f"{path}: helper={has_helper} call={has_call}")
        return 0 if (has_helper and has_call) else 1
    if has_helper and has_call:
        print(f"{path}: already patched")
        return 0

    if not has_helper:
        assert src.count(ANCHOR_HELPER) == 1, f"helper anchor count={src.count(ANCHOR_HELPER)}"
        src = src.replace(ANCHOR_HELPER, HELPER.strip("\n") + "\n\n" + ANCHOR_HELPER, 1)
    if not has_call:
        # 锚点：_forward_core_decode_non_spec 函数体内的第一个 causal_conv1d_update 调用
        # （同名调用在 spec 路径也出现，故按函数切片定位，不能用全局 replace）
        fn_start = src.index("def _forward_core_decode_non_spec(")
        j = src.index(ANCHOR_CALL, fn_start)
        src = src[:j] + CALL + src[j:]

    bak = path + ".q4bak"
    if not os.path.exists(bak):
        shutil.copy2(path, bak)
    open(path, "w", encoding="utf-8").write(src)
    py_compile.compile(path, doraise=True)
    print(f"{path}: patched (backup {os.path.basename(bak)})")
    return 0


def revert(path):
    bak = path + ".q4bak"
    if not os.path.exists(bak):
        print(f"{path}: no backup, skip")
        return 1
    shutil.copy2(bak, path)
    py_compile.compile(path, doraise=True)
    print(f"{path}: reverted")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("paths", nargs="+")
    args = ap.parse_args()
    rc = 0
    for p in args.paths:
        rc |= revert(p) if args.revert else patch(p, args.check)
    return rc


if __name__ == "__main__":
    sys.exit(main())
