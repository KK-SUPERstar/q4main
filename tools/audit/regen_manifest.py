#!/usr/bin/env python3
"""重生成 release/install_manifest_head.json。

py 取自 production_overlay 全部 .py，so 取自 release/lib_gfx936，
head 记录当前 git HEAD 提交。仅更新清单，不改动源码。
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess

REPO = os.getcwd()
ROOT = os.path.join(REPO, "production_overlay")
LIB = os.path.join(REPO, "release", "lib_gfx936")
MAN = os.path.join(REPO, "release", "install_manifest_head.json")


def sha(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def collect(root: str, ext: str) -> dict:
    out: dict[str, str] = {}
    for dp, _, names in os.walk(root):
        for n in sorted(names):
            if n.endswith(ext):
                rel = os.path.relpath(os.path.join(dp, n), root)
                out[rel] = sha(os.path.join(dp, n))
    return dict(sorted(out.items()))


def main() -> None:
    py = collect(ROOT, ".py")
    so: dict[str, str] = {}
    if os.path.isdir(LIB):
        for n in sorted(os.listdir(LIB)):
            if n.endswith(".so"):
                rel = os.path.join("vllm/models/qwen4_exp/amd/lib", n)
                so[rel] = sha(os.path.join(LIB, n))
    head = subprocess.run(
        ["git", "-C", REPO, "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    doc = {"head": head, "py": py, "so": so,
           "counts": {"py": len(py), "so": len(so)}}
    with open(MAN, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"manifest regenerated: py={len(py)} so={len(so)} head={head[:8]}")


if __name__ == "__main__":
    main()
