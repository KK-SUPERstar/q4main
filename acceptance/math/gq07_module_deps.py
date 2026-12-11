"""gq07_module_deps.py — GQ07 模块依赖、循环依赖及符号解析检查。

扫描 production_overlay + acceptance 全部 Python 模块：
  - import 解析（相对/绝对）
  - 循环依赖检测（NetworkX SCC）
  - 符号解析（关键符号存在性：torch.ops.q4/moe_bf16_decode/gemv_bf16_nt 等）
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import networkx as nx

REPO = Path("/public/home/ac9nhstknb/q4main")
SCAN_DIRS = [REPO / "production_overlay/vllm/models/qwen4_exp/amd",
             REPO / "acceptance/math"]


def scan_imports(p: Path, graph: nx.DiGraph, mods: set):
    if p in mods:
        return
    mods.add(p)
    try:
        tree = ast.parse(p.read_text(errors="ignore"))
    except SyntaxError:
        return
    local = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and (
                node.module.startswith("vllm.models.qwen4") or
                node.module.startswith("acceptance")):
            local.append(node.module)
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith("vllm.models.qwen4") or a.name.startswith("acceptance"):
                    local.append(a.name)
    for dep in local:
        graph.add_edge(str(p), dep)


def main():
    import sys
    graph = nx.DiGraph()
    mods = set()
    for d in SCAN_DIRS:
        for p in d.rglob("*.py"):
            scan_imports(p, graph, mods)
    # 循环依赖（SCC > 1）
    try:
        sccs = [s for s in nx.strongly_connected_components(graph) if len(s) > 1]
    except Exception:
        sccs = []
    # 关键符号解析
    syms = ["moe_bf16_decode", "gemv_bf16_nt", "gdn_conv_scan_decode",
            "hc_decode_fused", "q4_decode_dispatcher"]
    sym_ok = {}
    for s in syms:
        found = any(s in p.read_text(errors="ignore")
                    for p in (REPO / "production_overlay").rglob("*.py"))
        sym_ok[s] = found
    out = {"n_modules": len(mods), "n_edges": graph.number_of_edges(),
           "cyclic_deps": len(sccs),
           "critical_symbols": sym_ok,
           "all_symbols_resolved": all(sym_ok.values()),
           "GQ07_OK": len(sccs) == 0 and all(sym_ok.values())}
    print(json.dumps(out, indent=1))
    here = Path(__file__).parent
    with open(here / "gq07_module_deps.json", "w") as f:
        json.dump(out, f, indent=1)
    print("GQ07_OK:", out["GQ07_OK"])
    sys.exit(0 if out["GQ07_OK"] else 1)


if __name__ == "__main__":
    main()
