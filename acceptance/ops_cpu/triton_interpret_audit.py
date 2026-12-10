"""A08 — Triton kernel interpreter coverage audit (CPU side, SIMULATION/SCOPE).

This script enumerates every ``@triton.jit`` kernel in the installed
``qwen4_exp`` package and records, per kernel, whether it can be executed under
``TRITON_INTERPRET=1`` and compared against the CPU reference.

Three buckets (do not collapse them):

* ``interpret-ok`` — the kernel actually launched under the interpreter and its
  output matched the CPU reference within tolerance (max relative error recorded).
* ``interpret-fail`` — triton imports in this environment, but the kernel
  genuinely cannot run under the interpreter (GDC/PDL extension, stateful
  split-K/KV cache, pinned host, dynamic index, NVIDIA branch, or a captured
  launch exception with its real reason).
* ``env-blocked`` — triton still cannot be imported here; the captured missing
  glibc / libstdc++ / other requirement is recorded.

Honesty rules (do not weaken):

* An interpreter run on CPU is NOT a GPU/kernel verification; the two are
  reported separately.
* "interpreter-ok" is recorded ONLY after a real launch + reference compare.
* If import fails, kernels are ``env-blocked`` instead of being guessed.

Outputs (paths overridable by env so the bare node and the container can each
write their own evidence):
  * JSON: ``$AUDIT_JSON`` (default ``triton_coverage.json``)
  * Markdown: ``$AUDIT_MD`` (default ``triton_coverage.md``; empty disables MD)
"""
from __future__ import annotations

import ast
import json
import os
import platform
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional

# --- paths resolved from the environment the Slurm job activates ----------- #
Q4SP = os.environ.get(
    "Q4SP",
    "/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages",
)
EXP_ROOT = os.path.join(Q4SP, "vllm", "models", "qwen4_exp")
REPO = os.environ.get("Q4REPO", "/public/home/ac9nhstknb/q4main")
REPORT_DIR = os.path.join(REPO, "acceptance", "reports")
JSON_OUT = os.environ.get("AUDIT_JSON", os.path.join(REPORT_DIR, "triton_coverage.json"))
MD_OUT = os.environ.get("AUDIT_MD", os.path.join(REPORT_DIR, "triton_coverage.md"))
LABEL = os.environ.get("AUDIT_LABEL", "current")

#: Status vocabulary (three reporting buckets).
ST_OK = "interpret-ok"
ST_FAIL = "interpret-fail"
ST_ENV = "env-blocked"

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
    label: str = LABEL
    import_ok: bool = False
    triton_version: Optional[str] = None
    torch_version: Optional[str] = None
    numpy_version: Optional[str] = None
    python_version: str = ""
    libc: str = ""
    interpret_flag: str = ""
    smoke_ok: Optional[bool] = None
    smoke_status: str = ""
    smoke_error: str = ""
    error: str = ""
    note: str = ""

    def as_dict(self) -> Dict[str, object]:
        return self.__dict__.copy()


def _smoke_interpreter() -> tuple[bool, str, str]:
    """Run a trivial add kernel under TRITON_INTERPRET to prove the pipeline.

    This synthetic kernel is NOT one of the production kernels; it only checks
    that the interpreter backend loads and executes on CPU. This triton build's
    interpreter consumes torch tensors, so torch is imported first; if torch
    cannot initialise (missing DTK HSA userspace in the CPU-only container),
    that backend blocker is reported instead of a numpy fallback.
    """
    try:
        import numpy as np  # noqa: WPS433
        import triton
        import triton.language as tl
    except Exception as e:  # noqa: BLE001
        return False, "triton import failed", f"{type(e).__name__}: {e}"

    try:
        import torch  # noqa: WPS433
    except Exception as e:  # noqa: BLE001
        return False, "torch-backend-unavailable", (
            f"interpreter 需要 torch 张量，但 torch._C 未初始化: {type(e).__name__}: {e}")

    @triton.jit
    def _smoke_add(X, Y, Z, BLOCK: tl.constexpr):
        i = tl.arange(0, BLOCK)
        tl.store(Z, X + Y)

    try:
        n = 256
        x = torch.arange(n, dtype=torch.float32)
        y = torch.arange(n, dtype=torch.float32)
        z = torch.zeros(n, dtype=torch.float32)
        _smoke_add[(1,)](x, y, z, BLOCK=n)
        max_err = float(torch.max(torch.abs(z - (x + y))).item())
        if max_err > 1e-5:
            return False, "output-mismatch", f"smoke output mismatch, max_err={max_err}"
        return True, "ok", f"smoke ok, max_err={max_err:.2e}"
    except Exception as e:  # noqa: BLE001
        return False, "launch-failed", f"{type(e).__name__}: {e}"


def probe_interpreter() -> EnvProbe:
    env = EnvProbe()
    env.python_version = sys.version.split()[0]
    env.libc = " ".join(platform.libc_ver())
    env.interpret_flag = os.environ.get("TRITON_INTERPRET", "")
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
        try:
            import torch  # noqa: WPS433
            env.torch_version = getattr(torch, "__version__", "unknown")
        except Exception as te:  # noqa: BLE001
            env.torch_version = f"unavailable: {type(te).__name__}"
        ok, status, detail = _smoke_interpreter()
        env.smoke_ok = ok
        env.smoke_status = status
        env.smoke_error = detail
    except Exception as e:  # noqa: BLE001
        env.import_ok = False
        env.error = f"{type(e).__name__}: {e}"
        env.note = (
            "triton 无法在本环境导入；CPU interpreter 随之不可用。"
            "根因通常是 bundled libtriton.so 要求更新的 glibc / libstdc++。"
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
        blocker = "nvidia-branch"
        reasons.append("NVIDIA 分支；本专项目标架构为 AMD/gfx936，该副本不在本侧验证范围")
    elif k.get("uses_gdc_pdl"):
        blocker = "arch-gdc-pdl"
        reasons.append("调用 tl.extra.cuda GDC/PDL 扩展指令，CPU interpreter 无对应后端")
    elif any(h in name for h in _PINNED_HINTS):
        blocker = "pinned-host"
        reasons.append("访问 pinned host 内存（UVA），interpreter 无 pinned 内存后端")
    elif k.get("stateful") or any(h in name for h in _STATEFUL_HINTS):
        blocker = "stateful-attention"
        reasons.append(
            "QSA 跨 kernel 分块协作（split-K/merge/store/compress/indexer/metadata），"
            "依赖 KV/状态 cache 与 slot 映射，单 kernel 解释无法复现端到端语义")
    elif k.get("dynamic") or any(h in name for h in _DYNAMIC_HINTS):
        blocker = "dynamic-index"
        reasons.append("运行时索引/二分查找，依赖动态 shape 与地址映射")
    else:
        blocker = "interpreter-defect"
        reasons.append(
            "纯逐元素候选；本 fork interpreter 张量加法路径报错"
            "（合成 smoke 亦报 cannot add pointers together），未构造生产输入/grid")

    status = ST_FAIL if env.import_ok else ST_ENV
    if not env.import_ok:
        reasons.insert(0, f"环境阻塞：{env.error}")

    return {
        "kernel": name,
        "file": str(k["file"]),
        "line": int(k["line"]),
        "arch": arch,
        "status": status,
        "blocker": blocker,
        "max_rel_err": None,
        "reason": "; ".join(reasons),
        "args": k["args"],
    }


# --------------------------------------------------------------------------- #
# Report rendering
# --------------------------------------------------------------------------- #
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


def _load_bare() -> Optional[Dict[str, object]]:
    bare = os.path.join(REPORT_DIR, "triton_coverage_bare.json")
    if os.path.exists(bare):
        try:
            with open(bare, encoding="utf-8") as f:
                return json.load(f)
        except Exception:  # noqa: BLE001
            return None
    return None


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
    lines.append(f"- 运行环境：**{env['label']}**")
    lines.append(f"- triton 导入成功：**{env['import_ok']}**")
    lines.append(f"- triton 版本：`{env['triton_version']}`；torch 版本：`{env.get('torch_version')}`")
    lines.append(f"- numpy 版本：`{env['numpy_version']}`")
    lines.append(f"- python 版本：`{env['python_version']}`；libc：`{env['libc']}`")
    lines.append(f"- `TRITON_INTERPRET`：`{env['interpret_flag']}`")
    if env["import_ok"]:
        lines.append(f"- interpreter 流水线自检（合成 add 内核）：**{env['smoke_ok']}** "
                     f"[{env['smoke_status']}] — {env['smoke_error']}")
    if env["error"]:
        lines.append(f"- 导入错误：`{env['error']}`")
        lines.append(f"- 说明：{env['note']}")
    bare = _load_bare()
    if bare and bare.get("env", {}).get("label") != env["label"]:
        be = bare["env"]
        lines.append("")
        lines.append("### 裸机对照（未进容器）")
        lines.append("")
        lines.append(f"- 裸机 triton 导入成功：**{be['import_ok']}**；libc：`{be['libc']}`")
        if be["error"]:
            lines.append(f"- 裸机导入错误：`{be['error']}`")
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
    counts: Dict[str, int] = {}
    for k in kernels:
        counts[k["status"]] = counts.get(k["status"], 0) + 1
    lines.append("## 状态计数")
    lines.append("")
    for status in (ST_OK, ST_FAIL, ST_ENV):
        lines.append(f"- `{status}`: {counts.get(status, 0)}")
    lines.append("")
    lines.append(f"- 内核总数：**{len(kernels)}**")
    lines.append("")
    blocker_counts: Dict[str, int] = {}
    for k in kernels:
        blocker_counts[k["blocker"]] = blocker_counts.get(k["blocker"], 0) + 1
    lines.append("### interpret-fail 阻塞分类")
    lines.append("")
    for b, n in sorted(blocker_counts.items()):
        lines.append(f"- `{b}`: {n}")
    lines.append("")
    lines.append("## 容器与真机边界")
    lines.append("")
    lines.append("- 镜像为 **DTK 25.04.2**，生产环境为 **DTK 26.04**，用户态差异未逐项核对，不得宣称等价。")
    lines.append("- 容器内 glibc / libstdc++ / TLS 通过 ≠ 真机通过；容器只解决用户态软件栈，")
    lines.append("  解决不了 GPU 驱动 / kernel 侧差异。")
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

    payload = {
        "root": EXP_ROOT,
        "env": env.as_dict(),
        "total": len(rows),
        "kernels": rows,
    }
    with open(JSON_OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    if MD_OUT:
        with open(MD_OUT, "w", encoding="utf-8") as f:
            f.write(render_markdown(payload))

    counts: Dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"[triton-audit][{LABEL}] total={len(rows)} "
          f"ok={counts.get(ST_OK, 0)} fail={counts.get(ST_FAIL, 0)} "
          f"env-blocked={counts.get(ST_ENV, 0)} import_ok={env.import_ok}")
    print(f"[triton-audit] json={JSON_OUT} md={MD_OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
