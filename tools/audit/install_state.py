#!/usr/bin/env python3
"""install_state — 安装态一致性审计（针对"实际部署代码"，不是仓库源码）。

背景（本轮真机缺陷）：仓库 overlay 只覆盖 7 个算子实现文件，而 6 个**接线文件**
（model.py / __init__.py / qwen_gdn_linear_attn.py / unquantized_fused_moe_method.py /
logits_processor.py / routed_experts.py）只在 venv 里、靠 patch 脚本就地改。
=> 任何"源码级通过"都无法保证安装态一致。

检查项：
  I1 overlay → 安装态 逐文件 SHA256（MISS / DIFF / SAME）
  I2 补丁标记在位（每个组件必须能在安装态文件里 grep 到标记）
  I3 接线调用点存在（文件里必须真的调用到分发函数，不只是 import）
  I4 死代码（ops/*.py 无人 import 且无调用点）
  I5 未跟踪接线文件清单（存在"只在安装态"的文件 → 可复现性断点）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

OVERLAY_REL = "production_overlay/vllm"

# 组件 → 安装态文件 + 必须出现的标记 + 必须存在的调用表达式
WIRING = {
    "hc_mix": ("models/qwen4_exp/amd/hyperconnection.py", ["hc_decode_fused"], "hc_decode_fused("),
    "gdn_conv_scan": ("model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
                      ["Q4_GDN_FUSED_DISPATCH"], "gdn_fused"),
    "moe_monolithic": ("model_executor/layers/fused_moe/unquantized_fused_moe_method.py",
                       ["Q4_MOE_MONO_DISPATCH"], "moe_monolithic_attempt("),
    "moe_shared": ("model_executor/layers/fused_moe/unquantized_fused_moe_method.py",
                   ["Q4_MOE_SHARED_COMPAT"], "from vllm.models.qwen4_exp.amd.ops import moe_shared"),
    "q4_dispatcher": ("models/qwen4_exp/amd/model.py",
                      ["Q4_DISPATCHER_BOOT_CHECK"], "q4_decode_dispatcher"),
    "head_gemv": ("model_executor/layers/logits_processor.py",
                  ["Q4_GEMV_HEAD_DISPATCH"], "gemv_bf16_nt"),
    "kv_write_fallback": ("v1/attention/backends/flash_attn.py",
                          ["Q4-HYGON-FALLBACK"], None),
    "graph_gate": ("../vllm_fl/platform.py", ["VLLM_FL_HYGON_GRAPH"], "support_static_graph_mode"),
}
# 安装态里应当存在、但仓库 overlay 目前未跟踪的接线文件（I5 断点清单）
WIRING_ONLY_INSTALL = [
    "models/qwen4_exp/__init__.py",
    "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
    "model_executor/layers/fused_moe/routed_experts.py",
    "model_executor/layers/logits_processor.py",
]


def sha(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--installed", required=True, help="site-packages 目录")
    ap.add_argument("--json")
    a = ap.parse_args()
    sp = a.installed
    vllm = os.path.join(sp, "vllm")

    rep: dict = {"overlay": [], "markers": [], "wiring": [], "dead": [], "install_only": []}

    # I1 overlay 一致性
    ov_root = os.path.join(a.repo, OVERLAY_REL)
    for root, _, files in os.walk(ov_root):
        for fn in files:
            if not fn.endswith(".py"):
                continue
            src = os.path.join(root, fn)
            rel = os.path.relpath(src, ov_root)
            dst = os.path.join(vllm, rel)
            if not os.path.exists(dst):
                rep["overlay"].append({"file": rel, "state": "MISS"})
                continue
            same = sha(src) == sha(dst)
            rep["overlay"].append({"file": rel, "state": "SAME" if same else "DIFF"})

    # I2/I3 标记 + 调用点
    for name, (rel, marks, call) in WIRING.items():
        path = os.path.normpath(os.path.join(vllm, rel))
        if not os.path.exists(path):
            rep["markers"].append({"component": name, "state": "FILE_MISS", "file": rel})
            continue
        txt = open(path, "r", errors="ignore").read()
        miss = [m for m in marks if m not in txt]
        rep["markers"].append({"component": name, "state": "OK" if not miss else "MARKER_MISS",
                               "file": rel, "missing": miss})
        if call:
            rep["wiring"].append({"component": name, "file": rel,
                                  "state": "OK" if call in txt else "CALL_MISS"})

    # I4 死代码：ops/*.py 是否被其它文件 import
    ops_dir = os.path.join(vllm, "models/qwen4_exp/amd/ops")
    all_py = []
    for root, _, files in os.walk(vllm):
        for fn in files:
            if fn.endswith(".py"):
                all_py.append(os.path.join(root, fn))
    corpus = []
    for p in all_py:
        try:
            corpus.append(open(p, "r", errors="ignore").read())
        except OSError:
            pass
    corpus_txt = "\n".join(corpus)
    for fn in sorted(os.listdir(ops_dir)) if os.path.isdir(ops_dir) else []:
        if not fn.endswith(".py") or fn == "__init__.py":
            continue
        mod = fn[:-3]
        imported = re.search(rf"(from|import)\s+[\w.]*{re.escape(mod)}\b|{re.escape(mod)}\s+import", corpus_txt)
        if not imported:
            rep["dead"].append({"module": mod, "file": f"models/qwen4_exp/amd/ops/{fn}"})

    # I5 只在安装态的接线文件
    for rel in WIRING_ONLY_INSTALL:
        in_overlay = os.path.exists(os.path.join(ov_root, rel))
        in_inst = os.path.exists(os.path.join(vllm, rel))
        rep["install_only"].append({"file": rel, "overlay": in_overlay, "installed": in_inst,
                                    "break": in_inst and not in_overlay})

    bad = [x for x in rep["overlay"] if x["state"] != "SAME"] + \
          [x for x in rep["markers"] if x["state"] != "OK"] + \
          [x for x in rep["wiring"] if x["state"] != "OK"] + rep["dead"]
    print(f"overlay 比对 {len(rep['overlay'])} 个文件；标记 {len(rep['markers'])}；接线 {len(rep['wiring'])}；死代码 {len(rep['dead'])}")
    for x in bad:
        print("  FAIL", x)
    for x in rep["install_only"]:
        if x["break"]:
            print("  BREAK  只在安装态:", x["file"])
    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        json.dump(rep, open(a.json, "w"), indent=2, ensure_ascii=False)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
