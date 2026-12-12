#!/usr/bin/env python3
"""chain_matrix — 自研算子六级证据矩阵（源码/编译/接线/加载/执行/数值）。

六级定义（缺一级即为 BLOCKED，不允许用上一级"推断"下一级）：
  L1 源码   仓库内 ops/ 源文件存在，且带内核函数名
  L2 编译   release/lib_gfx936/*.so 存在 + 导出符号（readelf/nmpy）
  L3 接线   安装态 Python 侧存在调用点（来自 install_state 的 wiring 结果）
  L4 加载   运行期 /proc/<pid>/maps 出现该 .so（来自真机证据快照）
  L5 执行   运行期该路径被调用（来自 dispatch 日志/统计计数）
  L6 数值   CPU 差分测试存在且有最近一次 PASS 结果

用法：
  python3 tools/audit/chain_matrix.py --repo . \
     --installed <site-packages> --evidence evidence/20261212_realbox \
     --md docs/CHAIN_COVERAGE_MATRIX.md --json out/chain.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess

# (name, 源文件, src_root, 期望符号(源码/so 全文子串), 生产 so, 安装态接线文件, 接线标记, 数值测试)
OPS = [
    ("hc_mix", "q4_hc_gemv.hip", "lib", ["hc_up_gate_mix", "launch_up_gate_mix"], "libq4hc_gemv.so",
     "vllm/models/qwen4_exp/amd/hyperconnection.py", ["hc_decode_fused"], "acceptance/math"),
    ("gdn_conv_scan", "q4_gdn_conv_scan.hip", "lib", ["gdn_conv_scan_k"], "libq4gdncs.so",
     "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
     ["Q4_GDN_FUSED_DISPATCH"], "acceptance/math"),
    ("moe_indirect", "q4_moe_bf16_grouped_indirect.hip", "lib",
     ["q4_moe_grouped_bf16_indirect", "q4_moe_down_swiglu_h"], "libq4moe_bf16.so",
     "vllm/model_executor/layers/fused_moe/unquantized_fused_moe_method.py",
     ["Q4_MOE_FUSED_DISPATCH"], "acceptance/math"),
    ("head_gemv", "q4_gemv_bf16_nt.hip", "lib", ["q4_gemv_bf16_nt"], "libq4gemv_bf16_nt.so",
     "vllm/model_executor/layers/logits_processor.py", ["Q4_GEMV_HEAD_DISPATCH"], "acceptance/math"),
    ("decode_dispatcher", "q4_decode_dispatcher.py", "overlay", ["static_plan", "verify_plan"], None,
     "vllm/models/qwen4_exp/amd/ops/q4_decode_dispatcher.py", ["DISPATCH_TABLE"], None),
]


def syms(path: str):
    try:
        out = subprocess.run(["readelf", "--dyn-syms", "-W", path], capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return ""
    return out


def level_source(repo, src, root, syms_):
    p = os.path.join(repo, "ops/gfx936/lib" if root == "lib" else "production_overlay/vllm/models/qwen4_exp/amd/ops", src)
    if not os.path.exists(p):
        alt = glob.glob(os.path.join(repo, "ops/**/" + os.path.basename(src)), recursive=True)
        if not alt:
            return "MISS", ""
        p = alt[0]
    txt = open(p, "r", errors="ignore").read()
    ok = all(s in txt for s in syms_)
    return ("OK" if ok else "PART"), os.path.relpath(p, repo)


def level_compiled(repo, soname, want):
    if not soname:
        return "N/A", ""
    p = os.path.join(repo, "release/lib_gfx936", soname)
    if not os.path.exists(p):
        return "MISS", ""
    txt = syms(p)
    return ("OK" if all(w in txt for w in want) else "PART"), f"{soname}"


def level_wired(repo, installed, rel, marks):
    p = os.path.join(installed, rel)
    if not os.path.exists(p):
        return "MISS", ""
    t = open(p, "r", errors="ignore").read()
    return ("OK" if all(m in t for m in marks) else "MISS"), os.path.basename(rel)


def level_loaded(ev, soname):
    if not ev:
        return "UNKNOWN", ""
    for f in glob.glob(os.path.join(ev, "*maps*")):
        if soname and soname in open(f, errors="ignore").read():
            return "OK", os.path.basename(f)
    return "NOT_LOADED", ""


def level_executed(ev, name):
    if not ev:
        return "UNKNOWN", ""
    hits = os.path.join(ev, "08_op_dispatch_hits.txt")
    if os.path.exists(hits):
        t = open(hits, errors="ignore").read()
        if "reference.torch" in t and name in ("moe_indirect", "head_gemv"):
            return "FALLBACK", "op hits = reference.torch"
    for f in glob.glob(os.path.join(ev, "*.log")):
        t = open(f, errors="ignore").read()
        m = f"Q4_{name.upper()}"
        if m in t:
            return "OK", os.path.basename(f)
    return "UNKNOWN", ""


def level_numeric(repo, sub):
    if not sub:
        return "N/A", ""
    cands = glob.glob(os.path.join(repo, sub, "*.py")) + glob.glob(os.path.join(repo, sub, "*.json"))
    if not cands:
        return "MISS", ""
    return "TESTS_PRESENT", f"{len(cands)} files"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--installed", required=True)
    ap.add_argument("--evidence", default="")
    ap.add_argument("--md", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    rows = []
    for name, src, root, want, soname, rel, marks, num in OPS:
        l1 = level_source(a.repo, src, root, want)
        l2 = level_compiled(a.repo, soname, want)
        l3 = level_wired(a.repo, a.installed, rel, marks)
        l4 = level_loaded(a.evidence, soname)
        l5 = level_executed(a.evidence, name)
        l6 = level_numeric(a.repo, num)
        rows.append({"op": name, "L1": l1[0], "L2": l2[0], "L3": l3[0], "L4": l4[0],
                     "L5": l5[0], "L6": l6[0], "detail": {"L1": l1[1], "L2": l2[1], "L4": l4[1], "L5": l5[1]}})

    hdr = "| 算子 | L1 源码 | L2 编译 | L3 接线 | L4 加载 | L5 执行 | L6 数值 |\n|---|---|---|---|---|---|---|"
    lines = [hdr]
    for r in rows:
        lines.append(f"| {r['op']} | {r['L1']} | {r['L2']} | {r['L3']} | {r['L4']} | {r['L5']} | {r['L6']} |")
    md = "\n".join(lines) + "\n"
    print(md)
    if a.md:
        os.makedirs(os.path.dirname(a.md) or ".", exist_ok=True)
        open(a.md, "w").write("# 生产调用链覆盖矩阵（六级证据）\n\n> 由 tools/audit/chain_matrix.py 生成；UNKNOWN ≠ PASS，FALLBACK = 未走自研核。\n\n" + md)
    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        json.dump(rows, open(a.json, "w"), indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
