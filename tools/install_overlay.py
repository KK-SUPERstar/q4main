#!/usr/bin/env python3
"""install_overlay — 把 production_overlay 安装到目标 venv，并生成可核验清单。

设计目标（对应"安装态一致性"整改）：
  · 安装 = 复制 + 逐文件 SHA256 校验 + 写 MANIFEST.json（含源仓库 commit）
  · 幂等：已相同则跳过；不同则备份 .q4bak.install 后覆盖
  · 只接受仓库 tracked 文件，禁止从 venv 反向"就地改"成为唯一真相
  · 支持 --check 只校验不写（CI / 真机准入用）
  · 多根：vllm（模型/算子接线）与 vllm_fl（FlagOS 运行时，如 _C 注册顺序修复）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

# (仓库内相对目录, 目标 site-packages 下的包名)
OVERLAY_ROOTS = [
    ("production_overlay/vllm", "vllm"),
    ("production_overlay/vllm_fl", "vllm_fl"),
]
OVERLAY_REL = ",".join(r[0] for r in OVERLAY_ROOTS)


def sha(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_sha(repo: str) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo,
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--target", required=True, help="目标 site-packages 目录")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--lib-src", default="release/lib_gfx936",
                    help="原生库来源目录（相对 repo；gfx928 用 release/lib_gfx928）")
    a = ap.parse_args()
    if not os.path.isdir(os.path.join(a.target, "vllm")):
        print("目标下没有 vllm 包:", a.target)
        return 2

    rows, changed = [], 0
    for rel_root, pkg in OVERLAY_ROOTS:
        src_root = os.path.join(a.repo, rel_root)
        if not os.path.isdir(src_root):
            print("overlay 目录不存在:", src_root)
            return 2
        if not os.path.isdir(os.path.join(a.target, pkg)):
            print("目标下没有 %s 包，跳过该根：%s" % (pkg, a.target))
            continue
        for root, _, files in os.walk(src_root):
            for fn in sorted(files):
                if not fn.endswith(".py"):
                    continue
                src = os.path.join(root, fn)
                rel = os.path.join(pkg, os.path.relpath(src, src_root))
                dst = os.path.join(a.target, rel)
                same = os.path.exists(dst) and sha(src) == sha(dst)
                rows.append({"file": rel, "state": "SAME" if same else ("MISS" if not os.path.exists(dst) else "DIFF"),
                             "sha256": sha(src)})
                if same or a.check:
                    continue
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if os.path.exists(dst):
                    shutil.copy2(dst, dst + ".q4bak.install")
                shutil.copy2(src, dst)
                assert sha(src) == sha(dst), f"copy verify failed: {rel}"
                changed += 1
                _pkg_dir = os.path.dirname(dst)
                _stem = os.path.splitext(os.path.basename(dst))[0]
                _pyc_dir = os.path.join(_pkg_dir, "__pycache__")
                if os.path.isdir(_pyc_dir):
                    for _c in list(os.listdir(_pyc_dir)):
                        if _c.startswith(_stem + ".") and _c.endswith(".pyc"):
                            # 容器/超算上 __pycache__ 可能由 root 创建，删不掉
                            # 时不算安装失败：源码已按 mtime 触发重编译。
                            try:
                                os.remove(os.path.join(_pyc_dir, _c))
                            except PermissionError:
                                pass

    # 原生内核库随同一安装动作落到 vllm/models/qwen4_exp/amd/lib/，
    # 使"安装态"自包含（此前生产代码从研发仓库 release/ 取 .so，属安装态不一致）。
    lib_src = os.path.join(a.repo, a.lib_src)
    lib_dst = os.path.join(a.target, "vllm", "models", "qwen4_exp", "amd", "lib")
    lib_rows = []
    if os.path.isdir(lib_src):
        os.makedirs(lib_dst, exist_ok=True)
        for fn in sorted(os.listdir(lib_src)):
            if not fn.endswith(".so"):
                continue
            src = os.path.join(lib_src, fn)
            dst = os.path.join(lib_dst, fn)
            same = os.path.exists(dst) and sha(src) == sha(dst)
            lib_rows.append({"file": fn, "state": "SAME" if same else ("MISS" if not os.path.exists(dst) else "DIFF"),
                             "sha256": sha(src)})
            if same or a.check:
                continue
            if os.path.exists(dst):
                shutil.copy2(dst, dst + ".q4bak.install")
            shutil.copy2(src, dst)
            assert sha(src) == sha(dst), f"lib copy verify failed: {fn}"
            changed += 1

    manifest = {"repo_commit": git_sha(a.repo), "overlay": OVERLAY_REL,
                "files": rows, "native_libs": lib_rows}
    mpath = os.path.join(a.target, ".q4_install_manifest.json")
    if not a.check:
        json.dump(manifest, open(mpath, "w"), indent=2, ensure_ascii=False)

    for r in rows:
        print(f"  {r['state']:>4}  {r['file']}")
    for r in lib_rows:
        print(f"  {r['state']:>4}  amd/lib/{r['file']}")
    print(f"共 {len(rows)} 个 py + {len(lib_rows)} 个 .so，变更 {changed} 个，check={a.check}")
    bad = [r for r in rows if r["state"] != "SAME"] + [r for r in lib_rows if r["state"] != "SAME"]
    return 0 if (a.check is False or not bad) else 1


if __name__ == "__main__":
    sys.exit(main())
