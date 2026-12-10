"""A08 — Triton kernel interpreter coverage audit (CPU side, SIMULATION/SCOPE).

This script enumerates every ``@triton.jit`` kernel in the installed
``qwen4_exp`` package and records, per kernel, whether it can be executed under
``TRITON_INTERPRET=1`` on the CPU and compared against the CPU reference.

Scope and honesty rules (do not weaken):

* "解释执行通过" is recorded ONLY when the kernel actually launched under the
  interpreter and its output matched the CPU reference within tolerance. An
  interpreter run on CPU is NOT a GPU/kernel verification; the two are reported
  separately.
* If the environment cannot import triton (e.g. glibc / libstdc++ too old for
  the bundled ``libtriton.so``), every kernel is marked ``blocked-env`` with the
  captured environment error, instead of being guessed interpretable.
* Kernels that depend on accelerator-only extensions, pinned host memory,
  cross-kernel split-K cooperation or runtime binary search are listed with the
  concrete reason they are not interpreter-executable.

Outputs:
  * JSON: ``acceptance/reports/triton_coverage.json`` (machine readable)
  * Markdown: ``acceptance/reports/triton_coverage.md`` (the audit table)
"""
from __future__ import annotations

import ast
import json
import os
import platform
import sys
import traceback
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# --- paths resolved from the environment the Slurm job activates ----------- #
Q4SP = os.environ.get(
    "Q4SP",
    "/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages",
)
EXP_ROOT = os.path.join(Q4SP, "vllm", "models", "qwen4_exp")
REPO = os.environ.get("Q4REPO", "/public/home/ac9nhstknb/q4main")
REPORT_DIR = os.path.join(REPO, "acceptance", "reports")
JSON_OUT = os.path.join(REPORT_DIR, "triton_coverage.json")
MD_OUT = os.path.join(REPORT_DIR, "triton_coverage.md")

#: Status vocabulary.
ST_INTERPRETABLE = "interpretable"          # ran under interpreter, matched ref
ST_BLOCKED_ENV = "blocked-env"              # triton cannot be imported here
ST_UNSUPPORTED = "unsupported-op"           # interpreter up, op unsupported
ST_ARCH = "arch-specific"                   # accelerator-only extension
ST_STATEFUL = "stateful-attention"          # split-K / cache / multi-kernel
ST_DYNAMIC = "dynamic-shape"                # binary search / runtime indices
ST_PINNED = "pinned-host"                   # pinned host UVA
ST_NVIDIA = "nvidia-branch"                 # NVIDIA copy, out of AMD scope
ST_NOT_ATTEMPTED = "not-attempted"          # no bespoke input/grid built

# Kernel-name substrings that map to the QSA stateful / indexer family.
_STATEFUL_HINTS = (
    "splitk", "merge", "store_qsa", "compress", "indexer", "expand",
    "metadata", "mqa_paged", "qsa_mqa",
)
_DYNAMIC_HINTS = ("ngram_ids", "binary_search", "lookup")
_PINNED_HINTS = ("pinned",)


# --------------------------------------------------------------------------- #
# Static enumeration (AST, no triton import)
# --------------------------------------------------------------------------- #
def _decorator_is_triton_jit(dec: ast.AST) -> bool:
    if isinstance(dec, ast.Call):
        fn = dec.func
    else:
        fn = dec
    if not isinstance(fn, ast.Attribute) or fn.attr != "jit":
        return False
    node = fn.value
    while isinstance(node, ast.Attribute):
        node = node.value
    return isinstance(node, ast.Name) and node.id == "triton"


def _arch_of(path: str) -> str:
    parts = path.replace(os.sep, "/").split("/")
    for tag in ("amd", "nvidia", "common"):
        if tag in parts:
            return tag
    return "unknown"


def static_enumerate(root: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    if not os.path.isdir(root):
        return rows
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for fn in filenames:
            if not fn.endswith(".py") or ".bak" in fn:
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, root)
            try:
                src = open(path, encoding="utf-8").read()
                tree = ast.parse(src)
            except Exception as e:  # noqa: BLE001
                rows.append({"file": rel, "error": f"parse: {e!r}"})
                continue
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if not any(_decorator_is_triton_jit(d) for d in node.decorator_list):
                    continue
                body = ast.get_source_segment(src, node) or ""
                uses_gdc = "tl.extra.cuda" in body
                stateful = any(t in body for t in (
                    "state_cache", "state_table", "compressed_cache", "slot",
                    "visible_blocks", "token_to_req", "query_start_loc"))
                dynamic = any(t in body for t in (
                    "binary_search", "qsl_ptr", "token_map", "num_reqs"))
                rows.append({
                    "kernel": node.name,
                    "file": rel,
                    "line": node.lineno,
                    "arch": _arch_of(rel),
                    "args": [a.arg for a in node.args.args],
                    "uses_gdc_pdl": uses_gdc,
                    "stateful": stateful,
                    "dynamic": dynamic,
                })
    rows.sort(key=lambda r: (r.get("file", ""), r.get("line", 0)))
    return rows


# --------------------------------------------------------------------------- #
# Environment probe
# --------------------------------------------------------------------------- #
@dataclass
class EnvProbe:
    import_ok: bool = False
    triton_version: Optional[str] = None
    numpy_version: Optional[str] = None
    libc: str = ""
    error: str = ""
    note: str = ""

    def as_dict(self) -> Dict[str, object]:
        return self.__dict__.copy()


def probe_interpreter() -> EnvProbe:
    env = EnvProbe()
    env.libc = " ".join(platform.libc_ver())
    os.environ["TRITON_INTERPRET"] = "1"
    try:
        import numpy  # noqa: WPS433
        env.numpy_version = numpy.__version__
    except Exception as e:  # noqa: BLE001
        env.numpy_version = f"unavailable: {e!r}"
    try:
        import triton  # noqa: WPS433
        env.import_ok = True
        env.triton_version = getattr(triton, "__version__", "unknown")
    except Exception as e:  # noqa: BLE001
        env.import_ok = False
        env.error = f"{type(e).__name__}: {e}"
        env.note = (
            "triton 无法在本环境导入；CPU interpreter 随之不可用。常见根因："
            "bundled libtriton.so 要求更新的 glibc / libstdc++，而节点系统库较旧。"
        )
    return env


# --------------------------------------------------------------------------- #
# Per-kernel classification
# --------------------------------------------------------------------------- #
def classify(k: Dict[str, object], env: EnvProbe) -> Dict[str, object]:
    name = str(k["kernel"])
    arch = str(k["arch"])
    reasons: List[str] = []

    if arch == "nvidia":
        reasons.append("NVIDIA 分支；本专项目标架构为 AMD/gfx936，该副本不在本侧验证范围")
        status = ST_NVIDIA
    elif k.get("uses_gdc_pdl"):
        reasons.append("调用 tl.extra.cuda GDC/PDL 扩展指令，CPU interpreter 无对应后端")
        status = ST_ARCH
    elif any(h in name for h in _PINNED_HINTS):
        reasons.append("访问 pinned host 内存（UVA），interpreter 无 pinned 内存后端")
        status = ST_PINNED
    elif k.get("stateful") or any(h in name for h in _STATEFUL_HINTS):
        reasons.append(
            "QSA 跨 kernel 分块协作（split-K/merge/store/compress/indexer/metadata），"
            "依赖 KV/状态 cache 与 slot 映射，单 kernel 解释无法复现端到端语义")
        status = ST_STATEFUL
    elif k.get("dynamic") or any(h in name for h in _DYNAMIC_HINTS):
        reasons.append("运行时索引/二分查找，依赖动态 shape 与地址映射")
        status = ST_DYNAMIC
    else:
        status = ST_NOT_ATTEMPTED
        reasons.append("纯逐元素候选；未为本环境构造 bespoke 输入/grid")

    if not env.import_ok:
        # Environment blocker overrides: nothing can run when triton cannot load.
        reasons.insert(0, f"环境阻塞：{env.error}")
        status = ST_BLOCKED_ENV

    return {
        "kernel": name,
        "file": str(k["file"]),
        "line": int(k["line"]),
        "arch": arch,
        "status": status,
        "max_rel_err": None,
        "reason": "; ".join(reasons),
        "args": k["args"],
    }


# --------------------------------------------------------------------------- #
# Crafted interpreter attempts (only reached when env.import_ok is True)
# --------------------------------------------------------------------------- #
def attempt_crafted(rows: List[Dict[str, object]], env: EnvProbe) -> None:
    """Best-effort interpreter launch for the simple elementwise candidates.

    Kept deliberately small and defensive: each launch is wrapped so a missing
    arg/shape produces an ``unsupported-op`` record rather than crashing the
    audit. Kernels we did not build inputs for stay ``not-attempted``.
    """
    if not env.import_ok:
        return
    # TODO(A08, 真机/可用环境): register crafted (inputs, grid, reference) for
    # the elementwise kernels here and compare against acceptance/ops_cpu
    # references. No GPU kernel is validated by such a CPU run.
    for row in rows:
        if row["status"] == ST_NOT_ATTEMPTED:
            row["reason"] += "；环境可导入 triton，但本轮未构造解释执行输入"


# --------------------------------------------------------------------------- #
# Report rendering
# --------------------------------------------------------------------------- #
#: CPU Reference 算子族（acceptance/ops_cpu/reference.py）与本包内核的对应关系。
#: 用于说明“哪些参考族有 triton 内核对应、哪些没有”；对应关系本身不构成 GPU 验证。
REF_FAMILIES: List[Dict[str, str]] = [
    {"family": "gemv", "reference": "gemv_naive / gemv_vec",
     "triton": "本包内无 triton.jit（GEMV 走 HIP/CuTe 路径）", "coverage": "无对应 triton 内核"},
    {"family": "moe grouped GEMM", "reference": "moe_grouped_naive / vec",
     "triton": "本包内无 triton.jit（grouped GEMM 走 low_latency_gemm / CuTe）", "coverage": "无对应 triton 内核"},
    {"family": "QSA attention", "reference": "qsa_naive / qsa_vec",
     "triton": "amd/ops/qsa.py、common/qsa_cache.py 各内核（状态化分块协作）", "coverage": "有对应，待真机/可用环境核验"},
    {"family": "GDN (gated delta rule)", "reference": "gdn_naive / gdn_vec",
     "triton": "本包内无 triton.jit（GDN 在 HIP 源码 ops/gdn）", "coverage": "无对应 triton 内核"},
    {"family": "PLE n-gram embedding", "reference": "ple_ngram / ple_ngram_vec",
     "triton": "common/ops/ple.py、common/ngram_embedding.py 各内核", "coverage": "有对应，待真机/可用环境核验"},
    {"family": "MTP draft verify", "reference": "mtp_accept",
     "triton": "本包内无 triton.jit（mtp.py 为组合逻辑）", "coverage": "无对应 triton 内核"},
    {"family": "TP shard / offload", "reference": "tp_row_reduce / offload_roundtrip",
     "triton": "纯 CPU 参考，无对应 GPU 内核", "coverage": "无对应 triton 内核"},
]


def render_markdown(payload: Dict[str, object]) -> str:
    env = payload["env"]
    kernels = payload["kernels"]
    lines: List[str] = []
    lines.append("# A08 Triton Interpreter / CPU Reference 覆盖表")
    lines.append("")
    lines.append("> 口径声明：**解释执行（CPU interpreter）通过 ≠ GPU 算子验证通过**。")
    lines.append("> 本表只记录 CPU 侧 interpreter 与 CPU Reference 的对照结果；真机 DCU 上的")
    lines.append("> 算子正确性、性能与数值稳定性仍需在硬件上另行验收。")
    lines.append("")
    lines.append("## 环境探针")
    lines.append("")
    lines.append(f"- triton 导入成功：**{env['import_ok']}**")
    lines.append(f"- triton 版本：`{env['triton_version']}`")
    lines.append(f"- numpy 版本：`{env['numpy_version']}`")
    lines.append(f"- libc：`{env['libc']}`")
    if env["error"]:
        lines.append(f"- 导入错误：`{env['error']}`")
        lines.append(f"- 说明：{env['note']}")
    lines.append("")
    lines.append("## 内核覆盖表")
    lines.append("")
    lines.append("| # | 内核 | 分支 | 源文件:行 | 状态 | 最大相对误差 | 原因 / 备注 |")
    lines.append("|---|------|------|-----------|------|--------------|-------------|")
    for i, k in enumerate(kernels, 1):
        err = "—" if k["max_rel_err"] is None else f"{k['max_rel_err']:.3e}"
        reason = k["reason"].replace("|", "/")
        lines.append(
            f"| {i} | `{k['kernel']}` | {k['arch']} | "
            f"`{k['file']}:{k['line']}` | {k['status']} | {err} | {reason} |"
        )
    lines.append("")
    # Summary counts.
    counts: Dict[str, int] = {}
    for k in kernels:
        counts[k["status"]] = counts.get(k["status"], 0) + 1
    lines.append("## 状态计数")
    lines.append("")
    for status, n in sorted(counts.items()):
        lines.append(f"- `{status}`: {n}")
    lines.append("")
    lines.append(f"- 内核总数：**{len(kernels)}**")
    lines.append(f"- 可解释执行（interpretable）：**{counts.get(ST_INTERPRETABLE, 0)}**")
    lines.append("")
    lines.append("## CPU Reference 算子族对照")
    lines.append("")
    lines.append("| 参考族 | CPU Reference 实现 | 本包 triton 内核对应 | 覆盖情况 |")
    lines.append("|--------|--------------------|----------------------|----------|")
    for fam in REF_FAMILIES:
        lines.append(f"| {fam['family']} | `{fam['reference']}` | {fam['triton']} | {fam['coverage']} |")
    lines.append("")
    lines.append("> 说明：参考族的数学正确性由 `acceptance/ops_cpu/test_ops_cpu.py`、"
                 "`test_tiny_model.py` 在 CPU 上固定；上表只标注 triton 内核对应关系，"
                 "不代表 GPU 算子已验证。")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    os.makedirs(REPORT_DIR, exist_ok=True)
    static = static_enumerate(EXP_ROOT)
    env = probe_interpreter()
    rows = [classify(k, env) for k in static]
    attempt_crafted(rows, env)

    payload = {
        "root": EXP_ROOT,
        "env": env.as_dict(),
        "total": len(rows),
        "kernels": rows,
    }
    with open(JSON_OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    with open(MD_OUT, "w", encoding="utf-8") as f:
        f.write(render_markdown(payload))

    n_ok = sum(1 for r in rows if r["status"] == ST_INTERPRETABLE)
    print(f"[triton-audit] total={len(rows)} interpretable={n_ok} "
          f"import_ok={env.import_ok}")
    print(f"[triton-audit] json={JSON_OUT}")
    print(f"[triton-audit] md={MD_OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
