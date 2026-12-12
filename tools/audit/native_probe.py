#!/usr/bin/env python3
"""native_probe — 原生扩展/自研库加载失败的显式诊断（正式验收模式禁止静默回退）。

输出四类结论：
  MISSING_DEP   缺动态库（解析 ImportError 文本，给出缺失 soname）
  ABI_MISMATCH  GLIBCXX/GLIBC 版本不足
  SYMBOL_MISS   找不到符号
  SILENT_SWALLOW 代码里用裸 except 吞掉加载失败（必须整改为显式告警/失败）
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import subprocess
import sys

PROBES = ["vllm._C", "vllm._C_stable_libtorch", "vllm._rocm_C", "amdsmi", "vllm_fl._C"]


def classify(msg: str) -> str:
    if "No module named" in msg:
        return "NOT_PRESENT"
    if "cannot open shared object file" in msg:
        return "MISSING_DEP"
    if "GLIBCXX_" in msg or "GLIBC_" in msg:
        return "ABI_MISMATCH"
    if "undefined symbol" in msg:
        return "SYMBOL_MISS"
    return "OTHER"


def probe_one(name: str) -> dict:
    try:
        importlib.import_module(name)
        return {"module": name, "status": "OK"}
    except Exception as e:  # noqa: BLE001 — 诊断工具必须捕获全部
        msg = f"{type(e).__name__}: {e}"
        rec: dict = {"module": name, "status": "FAIL", "kind": classify(msg), "error": msg}
        m = re.search(r"(lib[\w.+-]+\.so[\w.]*): cannot open shared object file", msg)
        if m:
            rec["missing_soname"] = m.group(1)
        m = re.search(r"version `([^']+)' not found", msg)
        if m:
            rec["required_version"] = m.group(1)
        return rec


def scan_silent(repo: str, installed: str) -> list:
    """找出把原生模块导入失败吞掉的 except 块（本轮真机 log 中完全不可见的根因）。"""
    hits = []
    targets = []
    vllm_fl_init = os.path.join(installed, "vllm_fl", "__init__.py")
    if os.path.exists(vllm_fl_init):
        targets.append(vllm_fl_init)
    for root, _, files in os.walk(os.path.join(repo, "production_overlay")):
        for f in files:
            if f.endswith(".py"):
                targets.append(os.path.join(root, f))
    for p in targets:
        try:
            lines = open(p, "r", errors="ignore").read().splitlines()
        except OSError:
            continue
        for i, line in enumerate(lines):
            if "vllm_fl._C" in line and "import" in line:
                ctx = "\n".join(lines[max(0, i - 6):i + 6])
                if re.search(r"except\s*\(([^)]*)\)|except\s+\w+", ctx) and "logger.debug" in ctx:
                    hits.append({"file": p, "line": i + 1, "why": "debug-level swallow"})
    return hits


def lib_resolution_report(repo: str) -> dict:
    """读取 _libresolve 的解析状态（若本进程已加载过自研库）。

    说明：L4「加载」级证据需要运行期事实；本函数只做"解析来源"取证，
    不推断是否真的 dlopen 成功（那由 /proc/<pid>/maps 判定）。
    """
    import importlib.util
    p = os.path.join(repo, "production_overlay/vllm/models/qwen4_exp/amd/ops/_libresolve.py")
    if not os.path.exists(p):
        return {"error": "resolver_missing"}
    spec = importlib.util.spec_from_file_location("_q4_libresolve_probe", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.native_lib_resolution()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--installed", required=True)
    ap.add_argument("--json", default="")
    ap.add_argument("--skip-import", action="store_true")
    a = ap.parse_args()
    rows = [] if a.skip_import else [probe_one(m) for m in PROBES]
    silent = scan_silent(a.repo, a.installed)
    for r in rows:
        print(f"[{r['status']:>4}] {r['module']:<26} {r.get('kind','')} {r.get('missing_soname','')} {r.get('required_version','')}")
    for s in silent:
        print(f"[SILENT] {s['file']}:{s['line']} {s['why']}")
    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        json.dump({"probes": rows, "silent_swallow": silent}, open(a.json, "w"), indent=2, ensure_ascii=False)
    return 0 if all(r["status"] == "OK" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
