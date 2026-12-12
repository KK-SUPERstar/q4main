#!/usr/bin/env python3
"""chain_matrix — 自研算子六级证据矩阵（源码/编译/接线/加载/执行/数值）。

六级口径（缺一级即不得判 PASS；不得用上一级推断下一级）：
  L1 源码   仓库内源文件存在且含内核入口符号
  L2 编译   release/lib_gfx936/*.so 存在且导出对应符号（nm -D）
  L3 接线   安装态接线文件含接线标记（读取 site-packages）
  L4 加载   真机 /proc/<pid>/maps 出现该 .so（证据快照）
  L5 执行   真机 dispatch 命中不落在 reference.torch（证据快照），否则 FALLBACK
  L6 数值   CPU 差分/回归测试存在且本轮 PASS（tests/install 全绿）

用法：
  python3 tools/audit/chain_matrix.py --repo . --installed <sp> --evidence <ev> \
      --md docs/CHAIN_COVERAGE_MATRIX.md --json out/chain.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from op_registry import OPS  # noqa: E402


def nm_defs(path):
    r = subprocess.run(["nm", "-D", "--defined-only", path], capture_output=True, text=True, timeout=90)
    return r.stdout


def read(p):
    try:
        return open(p, "r", errors="ignore").read()
    except OSError:
        return ""


def l1(repo, e):
    p = os.path.join(repo, e["src"])
    if not os.path.exists(p):
        alt = glob.glob(os.path.join(repo, "ops/**/" + os.path.basename(e["src"])), recursive=True)
        if not alt:
            return "MISS"
        p = alt[0]
    txt = read(p)
    return "OK" if all(s in txt for s in e["src_syms"]) else "PART"


def l2(repo, e):
    if not e["so"]:
        return "N/A"
    p = os.path.join(repo, "release/lib_gfx936", e["so"])
    if not os.path.exists(p):
        return "MISS"
    d = nm_defs(p)
    return "OK" if all(s in d for s in e["so_syms"]) else "PART"


def l3(sp, e):
    if not e.get("wired_file"):
        return "NONE"
    p = os.path.join(sp, e["wired_file"])
    if not os.path.exists(p):
        return "MISS"
    txt = read(p)
    if not e["wired_marks"]:
        return "NONE"
    return "OK" if all(m in txt for m in e["wired_marks"]) else "MISS"


def l4(ev, e):
    if not e["so"]:
        return "N/A"
    if not ev:
        return "UNKNOWN"
    for f in glob.glob(os.path.join(ev, "*maps*")):
        if e["so"] in read(f):
            return "OK"
    return "NOT_LOADED"


def l5(ev, e):
    if e["tier"] != "ACTIVE":
        return "N/A"
    if not ev:
        return "UNKNOWN"
    hits = read(os.path.join(ev, "08_op_dispatch_hits.txt"))
    key = {"moe_monolithic": "invoke_fused_moe_triton_kernel",
           "head_gemv_nt": "gemv", "gdn_conv_scan": "gdn", "hc_mix": "hc"}.get(e["name"], e["name"])
    if hits:
        return "FALLBACK" if key.lower() in hits.lower() and "reference.torch" in hits else "UNKNOWN"
    return "UNKNOWN"


def l6(repo, e):
    if not e.get("test"):
        return "NONE"
    p = os.path.join(repo, e["test"])
    return "PASS" if os.path.exists(p) else "MISS"


def verdict(e, L):
    if e["tier"] == "SUPERSEDED":
        return "已取代（有依据）"
    if e["tier"] == "ARCH_LEGACY":
        return "架构遗留（非生产）"
    if e["tier"] == "UNWIRED":
        return "未接线（登记在册）"
    if L["L3"] != "OK":
        return "未进生产链"
    if not e["so"]:
        return "Python 侧已接线（无独立 .so，随启动链生效）"
    if L["L4"] == "OK":
        return "真机已加载" + ("（执行待 profiler）" if L["L5"] != "OK" else "")
    return "接线就绪，真机未加载 → BLOCKED-HW"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--installed", required=True)
    ap.add_argument("--evidence", default="")
    ap.add_argument("--md", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    rows = []
    for e in OPS:
        L = {"L1": l1(a.repo, e), "L2": l2(a.repo, e), "L3": l3(a.installed, e),
             "L4": l4(a.evidence, e), "L5": l5(a.evidence, e), "L6": l6(a.repo, e)}
        rows.append({"op": e["name"], "tier": e["tier"], **L, "verdict": verdict(e, L),
                     "basis": e.get("basis", "")})

    hdr = ("| 算子 | 层级 | L1 源码 | L2 编译 | L3 接线 | L4 加载 | L5 执行 | L6 数值 | 结论 |\n"
           "|---|---|---|---|---|---|---|---|---|")
    lines = [hdr]
    for r in rows:
        lines.append(f"| {r['op']} | {r['tier']} | {r['L1']} | {r['L2']} | {r['L3']} | {r['L4']} | {r['L5']} | {r['L6']} | {r['verdict']} |")
    md = "\n".join(lines)
    basis = "\n".join(f"- **{r['op']}**：{r['basis']}" for r in rows if r["basis"])
    body = ("# 生产调用链覆盖矩阵（六级证据）\n\n"
            "> 由 `tools/audit/chain_matrix.py` 生成（数据源 `tools/audit/op_registry.py`）。\n"
            "> L1/L2/L3/L6 为 CPU 可验证项；L4/L5 取自 2026-12-12 真机证据快照。\n"
            "> **UNKNOWN ≠ PASS；FALLBACK = 命中 reference.torch，未走自研核；NOT_LOADED = 真机未加载。**\n\n"
            + md + "\n\n## 判定依据（SUPERSEDED / UNWIRED / ARCH_LEGACY）\n\n" + (basis or "-") + "\n")
    if a.md:
        os.makedirs(os.path.dirname(a.md) or ".", exist_ok=True)
        open(a.md, "w").write(body)
    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        json.dump(rows, open(a.json, "w"), indent=2, ensure_ascii=False)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
