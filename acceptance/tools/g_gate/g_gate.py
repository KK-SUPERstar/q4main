"""C05 - G0 -> G9 one-shot admission gate orchestrator.

Strict order, structured per-stage JSON, human-readable summary, and hard
admission gates that abort the run on any of:

  * OOM / ``gpu_memory_utilization`` automatically lowered to fit;
  * silent switch to a low-performance fallback path;
  * model / operator precision significantly degraded.

Design rules (mirrors acceptance/g0g9/runner.py):

* Existing stages are reused verbatim; this package does not edit
  ``acceptance/g0g9/stages``.
* A GPU stage on a node with no device is SKIPPED, not failed.
* A hard gate is a hard stop: later stages are marked NOT_RUN instead of
  being executed on a degraded/half-started stack.
* ``--dry-run`` drives everything with fixture results on a CPU node; it
  proves argument parsing, stage ordering, report generation and gate
  judgement only. It never allocates a card and never loads weights.

Usage::

    python -m acceptance.tools.g_gate.g_gate --dry-run
    python -m acceptance.tools.g_gate.g_gate --dry-run --scenario oom
    python -m acceptance.tools.g_gate.g_gate            # real card window only
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from acceptance.g0g9 import hw_probe
from acceptance.g0g9.base import (
    Context,
    Stage,
    StageResult,
    Status,
    run_with_timeout,
)
from acceptance.g0g9.stages.g0_environment import G0Environment
from acceptance.g0g9.stages.g1_hardware import G1Hardware
from acceptance.g0g9.stages.g2_opload import G2OpLoad
from acceptance.g0g9.stages.g3_opnum import G3OpNumerics
from acceptance.g0g9.stages.g4_oppref import G4OpPerf
from acceptance.g0g9.stages.g5_rccl import G5Rccl
from acceptance.g0g9.stages.g6_worker import G6Worker
from acceptance.g0g9.stages.g7_enginecore import G7EngineCore
from acceptance.g0g9.stages.g8_model import G8Model
from acceptance.g0g9.stages.g9_service import G9Service

from .supp_stages import G9Concurrency, G9Mtp, G9Stability

# ---------------------------------------------------------------------------
# Hard-gate rules
# ---------------------------------------------------------------------------

#: serve_config.GPU_MEMORY_UTILIZATION = 0.95. A reported utilization below
#: this floor means the launcher lowered the VRAM budget to fit - which per
#: project discipline hides a dirty card or a foreign process instead of
#: being negotiated.
MEM_UTIL_FLOOR = 0.90

_OOM_RE = re.compile(
    r"\bOOM\b|out of memory|HIP out of memory|CUDA out of memory|"
    r"RMM out of memory|memory allocation failed|alloc\w* out of memory",
    re.I,
)
# Note: the word "reference" alone (e.g. "CPU reference" numerics baseline)
# must NOT trip this gate. Only an actual fallback to a reference/slow backend
# matches here; explicit metric flags and layer_mode/backend are checked first.
_FALLBACK_RE = re.compile(
    r"reference implementation|reference backend|reference path|"
    r"fallback to reference|reference kernel implementation|"
    r"slow path|degraded path|triton fallback|cpu offload fallback",
    re.I,
)
_PRECISION_RE = re.compile(
    r"non-finite|\bnan\b|\binf\b|rel[_ ]err\w* (over|exceed)|"
    r"accuracy\w* degradation|output not finite",
    re.I,
)
_FALLBACK_MODES = {"fallback", "reference", "cpu", "triton", "slow", "degraded"}


def _blob(res: StageResult) -> str:
    parts = [res.detail or "", json.dumps(res.metrics, ensure_ascii=False, default=str)]
    return " ".join(parts)


def evaluate_gate(res: StageResult) -> List[Dict[str, Any]]:
    """Return triggered admission gates for one stage result.

    Every gate carries ``hard=True``: a hard gate fails the admission and
    aborts the remaining stages. Detection prefers explicit metric flags over
    regex on free text; free-text matches are recorded for human review.
    """
    gates: List[Dict[str, Any]] = []
    blob = _blob(res)
    m = res.metrics or {}

    # 1. OOM ---------------------------------------------------------------
    oom = bool(m.get("oom")) or bool(_OOM_RE.search(blob))
    if oom:
        gates.append({
            "gate": "oom",
            "hard": True,
            "reason": "out-of-memory / OOM observed; stack must not continue on "
                      "a degraded allocation",
            "evidence": res.detail[:400],
        })

    # 2. VRAM budget silently lowered -------------------------------------
    util = m.get("gpu_memory_utilization")
    if isinstance(util, (int, float)) and 0 < util < MEM_UTIL_FLOOR:
        gates.append({
            "gate": "memory_util_lowered",
            "hard": True,
            "reason": f"gpu_memory_utilization={util} below floor "
                      f"{MEM_UTIL_FLOOR}; VRAM budget was auto-lowered to fit",
            "evidence": res.detail[:400],
        })

    # 3. Silent fallback to a low-performance path ------------------------
    layer_mode = str(m.get("layer_mode") or m.get("backend") or "").lower()
    fallback = bool(m.get("fallback_triggered")) or layer_mode in _FALLBACK_MODES
    if not fallback:
        fallback = bool(_FALLBACK_RE.search(blob))
    if fallback:
        gates.append({
            "gate": "fallback_path",
            "hard": True,
            "reason": "low-performance fallback / reference path triggered "
                      "(native kernel not in use)",
            "evidence": res.detail[:400],
        })

    # 4. Precision degradation --------------------------------------------
    precision = bool(m.get("precision_degraded")) or m.get("layer_finite") is False
    if not precision:
        precision = bool(_PRECISION_RE.search(blob))
    if precision:
        gates.append({
            "gate": "precision_degraded",
            "hard": True,
            "reason": "output non-finite / numerics beyond tolerance / "
                      "precision degraded",
            "evidence": res.detail[:400],
        })

    return gates


# ---------------------------------------------------------------------------
# Stage registry
# ---------------------------------------------------------------------------

CORE_STAGES: List[Stage] = [
    G0Environment(), G1Hardware(), G2OpLoad(), G3OpNumerics(), G4OpPerf(),
    G5Rccl(), G6Worker(), G7EngineCore(), G8Model(), G9Service(),
]
SUPP_STAGES: List[Stage] = [G9Concurrency(), G9Stability(), G9Mtp()]
ALL_STAGES: List[Stage] = CORE_STAGES + SUPP_STAGES
BY_ID = {s.id: s for s in ALL_STAGES}


# ---------------------------------------------------------------------------
# Context / header
# ---------------------------------------------------------------------------

def _git(repo: Path, *args: str) -> str:
    try:
        p = subprocess.run(["git", "-C", str(repo), *args],
                            capture_output=True, text=True, timeout=20)
        return (p.stdout or "").strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def build_context(args: argparse.Namespace) -> Context:
    home = Path(os.environ.get("Q4HOME", str(Path.home())))
    repo = Path(args.repo or os.environ.get("Q4MAIN", home / "q4main"))
    ops = Path(os.environ.get("Q4OPS", repo / "release" / "lib_gfx936"))
    model = Path(os.environ.get("Q4MODEL",
                                home / "qwen4_vllm" / "model_qwen4_exp"))
    py = os.environ.get("Q4PY", sys.executable)
    state = repo / "acceptance" / "state"
    reports = Path(args.reports_dir) if args.reports_dir else \
        repo / "acceptance" / "reports" / "g_gate"
    evidence = repo / "acceptance" / "evidence"
    for d in (state, reports, evidence):
        d.mkdir(parents=True, exist_ok=True)
    return Context(
        home=home, repo=repo,
        git_commit=_git(repo, "rev-parse", "--short", "HEAD"),
        git_branch=_git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
        py=py, ops_dir=ops, model_dir=model, port=args.port,
        reports_dir=reports, state_dir=state, evidence_root=evidence,
        dry=args.dry_run,
    )


def build_header(ctx: Context, dry: bool) -> Dict[str, Any]:
    now = datetime.now(timezone.utc).astimezone()
    return {
        "stamp": time.strftime("%Y%m%d-%H%M%S"),
        "run_time": now.isoformat(timespec="seconds"),
        "host": platform.node(),
        "dry_run": dry,
        "git_commit": ctx.git_commit or "N/A",
        "git_branch": ctx.git_branch or "N/A",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "N/A"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION", "N/A"),
        "slurm_alloc_cpus": os.environ.get("SLURM_CPUS_PER_TASK", "N/A"),
        "slurm_nodes": os.environ.get("SLURM_JOB_NODELIST", "N/A"),
        "python": ctx.py,
        "dtk": os.environ.get("Q4DTK", "/public/software/compiler/dtk-26.04"),
    }


# ---------------------------------------------------------------------------
# Dry-run fixtures (CPU node, no cards, no weights)
# ---------------------------------------------------------------------------

def _fake_metrics(kind: str) -> Dict[str, Any]:
    if kind == "oom":
        return {"oom": True, "gpu_memory_utilization": 0.95}
    if kind == "fallback":
        return {"fallback_triggered": True, "backend": "reference",
                "layer_mode": "reference", "gpu_memory_utilization": 0.95}
    if kind == "precision":
        return {"layer_finite": False, "rel_err": 0.31, "precision_degraded": True}
    if kind == "nonhard":
        return {"rel_err": 0.02, "tol": 1e-2}
    return {
        "gpu_memory_utilization": 0.95,
        "layer_mode": "native",
        "layer_finite": True,
        "fallback_triggered": False,
    }


#: scenario -> stage id -> (status, fixture kind, detail)
FIXTURES: Dict[str, Dict[str, tuple]] = {
    "ok": {},
    "oom": {
        "G8": ("fail", "oom",
               "loading model: HIP out of memory (HSA allocation failed)"),
    },
    "fallback": {
        "G9": ("fail", "fallback",
               "MoE fell back to reference implementation; native kernel not used"),
    },
    "precision": {
        "G3": ("fail", "precision", "layer output non-finite; rel_err 0.31 > tol"),
    },
    "mixed": {
        "G3": ("fail", "nonhard", "gemv rel_err 0.020 > tol 1e-2"),
    },
}


def fake_result(stage: Stage, scenario: str) -> StageResult:
    fx = FIXTURES.get(scenario, {})
    if stage.id in fx:
        status_name, kind, detail = fx[stage.id]
        status = Status(status_name)
        return StageResult(stage.id, status, 0.01, detail, _fake_metrics(kind))
    metrics = _fake_metrics("ok")
    if stage.requires_gpu:
        # CPU-node dry run: GPU stages are reported PASS-by-fixture only to
        # prove orchestration; the header marks the whole run dry-run.
        return StageResult(stage.id, Status.PASS, 0.01,
                           f"[dry-run fixture] {stage.title}", metrics)
    return StageResult(stage.id, Status.PASS, 0.01,
                        f"[dry-run fixture] {stage.title}", metrics)


# ---------------------------------------------------------------------------
# Report writers
# ---------------------------------------------------------------------------

STATUS_ZH = {"pass": "通过", "fail": "失败", "skip": "跳过",
             "error": "异常", "not_run": "未执行"}


def write_json(summary: Dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return path


def write_markdown(summary: Dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = summary["header"]
    lines: List[str] = []
    lines.append("# G0-G9 准入门禁报告")
    lines.append("")
    lines.append("## 运行头")
    lines.append("")
    lines.append(f"- 时间：{h['run_time']}（dry-run={h['dry_run']}）")
    lines.append(f"- 主机：`{h['host']}`")
    lines.append(f"- 提交：`{h['git_commit']}`（分支 `{h['git_branch']}`）")
    lines.append(f"- Slurm Job ID：`{h['slurm_job_id']}`；分区：`{h['slurm_partition']}`"
                 f"；AllocCPUS：`{h['slurm_alloc_cpus']}`；节点：`{h['slurm_nodes']}`")
    lines.append(f"- 解释器：`{h['python']}`；DTK：`{h['dtk']}`")
    lines.append("")

    verdict = summary["verdict"]
    verdict_zh = {"PASS": "**准入通过**", "FAIL": "**准入失败**",
                  "NOT-ADMITTABLE": "**不可准入（无可见加速器）**",
                  "N/A": "**未执行（dry-run）**"}[verdict]
    lines.append("## 结论")
    lines.append("")
    lines.append(verdict_zh)
    if summary["hard_gates"]:
        lines.append("")
        lines.append("触发的硬门禁：")
        for g in summary["hard_gates"]:
            lines.append(f"- `{g['stage']}` **{g['gate']}**：{g['reason']}")
    lines.append("")

    counts = summary["counts"]
    lines.append(f"计数：PASS {counts.get('pass', 0)} / FAIL {counts.get('fail', 0)} "
                 f"/ SKIP {counts.get('skip', 0)} / ERROR {counts.get('error', 0)} "
                 f"/ NOT_RUN {counts.get('not_run', 0)}")
    lines.append("")

    lines.append("## 阶段明细")
    lines.append("")
    lines.append("| 阶段 | 状态 | 耗时(s) | 硬门禁 | 说明 |")
    lines.append("|---|---|---|---|---|")
    for r in summary["results"]:
        st = STATUS_ZH.get(r["status"], r["status"])
        gates = r.get("metrics", {}).get("gates") or []
        gate_txt = ", ".join(g["gate"] for g in gates) or "-"
        detail = (r.get("detail") or "").replace("\n", " ").replace("|", "/")
        if len(detail) > 240:
            detail = detail[:240] + "…"
        lines.append(f"| {r['stage']} | {st} | {r['duration_s']:.1f} | "
                     f"{gate_txt} | {detail} |")
    lines.append("")

    lines.append("## 关键指标")
    lines.append("")
    for r in summary["results"]:
        m = r.get("metrics") or {}
        m = {k: v for k, v in m.items() if k != "gates"}
        if not m:
            continue
        lines.append(f"### {r['stage']}")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(m, indent=2, ensure_ascii=False, default=str))
        lines.append("```")
        lines.append("")

    if summary.get("skipped_reasons"):
        lines.append("## 跳过说明")
        lines.append("")
        for sid, reason in summary["skipped_reasons"].items():
            lines.append(f"- `{sid}`：{reason}")
        lines.append("")

    path.write_text("\n".join(lines))
    return path


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def select_stages(args: argparse.Namespace) -> List[Stage]:
    if args.stage:
        want = [s.strip() for s in args.stage.split(",") if s.strip()]
        missing = [w for w in want if w not in BY_ID]
        if missing:
            raise SystemExit(f"unknown stage(s): {missing}; known: {list(BY_ID)}")
        return [BY_ID[w] for w in want]
    return list(ALL_STAGES)


def run_gate(args: argparse.Namespace) -> Dict[str, Any]:
    ctx = build_context(args)
    header = build_header(ctx, args.dry_run)
    chosen = select_stages(args)
    devs = hw_probe.torch_devices() if not args.dry_run else []

    results: List[StageResult] = []
    hard_gates: List[Dict[str, Any]] = []
    skipped_reasons: Dict[str, str] = {}
    aborted = False

    for stage in chosen:
        if aborted:
            results.append(StageResult(stage.id, Status.SKIP, 0.0,
                                       "未执行：前置硬门禁中止", {"not_run": True}))
            continue

        if args.dry_run:
            res = fake_result(stage, args.scenario)
        elif stage.requires_gpu and not devs:
            res = stage.skip(time.time(), "no accelerator on this node")
            skipped_reasons[stage.id] = "节点无可见加速器"
        else:
            res = run_with_timeout(stage, ctx)

        gates = evaluate_gate(res)
        res.metrics.setdefault("gates", gates)
        results.append(res)

        for g in gates:
            hard_gates.append({"stage": stage.id, **g})

        if gates and not args.keep_going:
            aborted = True

    # ---- verdict --------------------------------------------------------
    statuses = [r.status for r in results]
    counts = {
        "pass": sum(s is Status.PASS for s in statuses),
        "fail": sum(s is Status.FAIL for s in statuses),
        "skip": sum(s is Status.SKIP for s in statuses),
        "error": sum(s is Status.ERROR for s in statuses),
        "not_run": sum(bool(r.metrics.get("not_run")) for r in results),
    }

    if hard_gates:
        verdict = "FAIL"
    elif counts["fail"] or counts["error"]:
        verdict = "FAIL"
    elif args.dry_run:
        verdict = "N/A"
    elif counts["skip"] and not counts["pass"]:
        verdict = "NOT-ADMITTABLE"
    elif counts["pass"]:
        verdict = "PASS"
    else:
        verdict = "N/A"

    summary: Dict[str, Any] = {
        "header": header,
        "verdict": verdict,
        "counts": counts,
        "hard_gates": hard_gates,
        "skipped_reasons": skipped_reasons,
        "results": [r.to_dict() for r in results],
    }

    # per-stage evidence JSON
    stages_dir = ctx.reports_dir / "stages"
    stages_dir.mkdir(parents=True, exist_ok=True)
    for r in results:
        (stages_dir / f"{r.stage}-{header['stamp']}.json").write_text(
            json.dumps(r.to_dict(), indent=2, ensure_ascii=False))

    json_path = ctx.reports_dir / f"g_gate-{header['stamp']}.json"
    md_path = ctx.reports_dir / f"g_gate-{header['stamp']}.md"
    write_json(summary, json_path)
    write_markdown(summary, md_path)
    summary["report_json"] = str(json_path)
    summary["report_md"] = str(md_path)
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="g_gate",
                                 description="G0-G9 one-shot admission gate")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--stage", default=None,
                    help="comma list, e.g. G0,G9 (single stages)")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--reports-dir", default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="CPU-node fixture run; no card, no weights")
    ap.add_argument("--scenario", default="ok",
                    choices=list(FIXTURES.keys()),
                    help="dry-run fixture scenario")
    ap.add_argument("--keep-going", action="store_true",
                    help="continue after a hard gate (verdict still FAIL)")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)

    if args.list:
        for s in ALL_STAGES:
            gpu = "gpu" if s.requires_gpu else "cpu"
            print(f"{s.id:10s} [{gpu}] {s.timeout_s:7.0f}s  {s.title}")
        return 0

    summary = run_gate(args)
    print(f"[g_gate] verdict={summary['verdict']} "
          f"counts={summary['counts']}")
    print(f"[g_gate] json {summary['report_json']}")
    print(f"[g_gate] md   {summary['report_md']}")
    if summary["hard_gates"]:
        for g in summary["hard_gates"]:
            print(f"[g_gate] HARD GATE {g['stage']} {g['gate']}: {g['reason']}")
    return 1 if summary["verdict"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
