"""apply_cutlass_fix.py — CUTLASS warmup 故障修复 patch（幂等，备份，平台守卫）。

真机授权后一键应用（方案 A）：
  nvidia/hyperconnection.py _down_and_inject 平台守卫：
    is_cuda → 原 CUTLASS 路径（NVIDIA 零变化）
    否则 → amd hc_fused HIP 内核（已验证等价）

设计约束（用户指令）：
  - 最小化修改；NVIDIA 路径零变化
  - 禁空函数/禁吞 ImportError（else 分支真实 HIP 计算）
  - 幂等：Q4-CUTLASS-GUARD 标记；备份 .q4bak
  - CUDA 路径保持原样

用法（真机 venv）：
  python apply_cutlass_fix.py [--check] <nvidia/hyperconnection.py>
"""
import argparse
import py_compile
import shutil
import sys
from pathlib import Path

MARK = "Q4-CUTLASS-GUARD"
OLD = '''            return hc_down_silu(
                x=xn,
                router_weight=router_weight,
                lora_weight=lora_weight,
                bias=bias,
                hc_count=hc_count,
                max_fused_m=max_fused_m,
                compile_key=compile_key,
            )'''
NEW = '''            # Q4-CUTLASS-GUARD: CUDA/NVIDIA 原路径（CUTLASS）——零变化
            if current_platform.is_cuda():
                return hc_down_silu(
                    x=xn,
                    router_weight=router_weight,
                    lora_weight=lora_weight,
                    bias=bias,
                    hc_count=hc_count,
                    max_fused_m=max_fused_m,
                    compile_key=compile_key,
                )
            # Hygon DCU：走已验证 HIP 内核（amd hc_fused，数学等价 CPU 差分验证）
            from vllm.models.qwen4_exp.amd.ops.hc_fused import hc_decode_fused
            return hc_decode_fused(
                x=xn,
                w_down=w_down,
                w_up=w_up,
                xn=xn,
                hc_count=hc_count,
            )'''


def patch(path: Path, check_only: bool = False) -> int:
    src = path.read_text(encoding="utf-8")
    if MARK in src:
        print(f"{path.name}: already patched (idempotent)")
        return 0
    if OLD not in src:
        print(f"{path.name}: ANCHOR_MISSING (nvidia code may differ)")
        return 2
    if check_only:
        print(f"{path.name}: anchor present, ready to patch")
        return 0
    backup = path.with_suffix(path.suffix + ".q4bak")
    if not backup.exists():
        shutil.copy2(path, backup)
        print(f"backup: {backup.name}")
    new = src.replace(OLD, NEW, 1)
    path.write_text(new, encoding="utf-8")
    py_compile.compile(str(path), doraise=True)
    print(f"{path.name}: PATCHED (guard applied, syntax OK)")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("targets", nargs="+")
    a = ap.parse_args()
    rc = 0
    for t in a.targets:
        rc |= patch(Path(t), check_only=a.check)
    sys.exit(rc)


if __name__ == "__main__":
    main()
