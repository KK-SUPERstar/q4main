"""Acceptance runner: stage selection, per-stage deadlines, checkpointing.

Design rules that matter for this project:

* Failure stops the run by default. 'Keep going' is opt-in, because a TP2
  server that half-started is not something to continue past silently.
* A GPU stage on a node with no device is SKIPPED by the runner, not failed by
  the stage, so the CPU-side engineering remains meaningful before cards arrive.
* Checkpoint state is invalidated when the commit, DTK or interpreter changes,
  so 'resume' can never splice results from a different build.
* The runner prints its own pid so an external watchdog can always clean up.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import hw_probe, report
from .base import Checkpoint, Context, Stage, StageResult, Status, run_with_timeout
from .stages.g0_environment import G0Environment
from .stages.g1_hardware import G1Hardware
from .stages.g2_opload import G2OpLoad
from .stages.g3_opnum import G3OpNumerics
from .stages.g4_oppref import G4OpPerf
from .stages.g5_rccl import G5Rccl
from .stages.g6_worker import G6Worker
from .stages.g7_enginecore import G7EngineCore
from .stages.g8_model import G8Model
from .stages.g9_service import G9Service

STAGES: list[Stage] = [
    G0Environment(), G1Hardware(), G2OpLoad(), G3OpNumerics(), G4OpPerf(),
    G5Rccl(), G6Worker(), G7EngineCore(), G8Model(), G9Service(),
]
BY_ID = {s.id: s for s in STAGES}


def _git(repo: Path, *args) -> str:
    try:
        p = subprocess.run(["git", "-C", str(repo), *args],
                           capture_output=True, text=True, timeout=20)
        return (p.stdout or "").strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def build_context(args) -> Context:
    home = Path(os.environ.get("Q4HOME", str(Path.home())))
    repo = Path(args.repo or os.environ.get("Q4MAIN", home / "q4main"))
    ops = Path(os.environ.get("Q4OPS", repo / "release" / "lib_gfx936"))
    model = Path(os.environ.get("Q4MODEL",
                                home / "qwen4_vllm" / "model_qwen4_exp"))
    py = os.environ.get("Q4PY", sys.executable)
    state = repo / "acceptance" / "state"
    reports = repo / "acceptance" / "reports"
    evidence = repo / "acceptance" / "evidence"
    for d in (state, reports, evidence):
        d.mkdir(parents=True, exist_ok=True)
    return Context(
        home=home, repo=repo,
        git_commit=_git(repo, "rev-parse", "--short", "HEAD"),
        git_branch=_git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
        py=py, ops_dir=ops, model_dir=model, port=args.port,
        reports_dir=reports, state_dir=state, evidence_root=evidence,
        dry=args.dry,
    )


def select(stages, args):
    if args.stage:
        want = [s.strip() for s in args.stage.split(",") if s.strip()]
        missing = [w for w in want if w not in BY_ID]
        if missing:
            raise SystemExit(f"unknown stage(s): {missing}; known: {list(BY_ID)}")
        return [BY_ID[w] for w in want]
    if args.from_stage:
        if args.from_stage not in BY_ID:
            raise SystemExit(f"unknown stage: {args.from_stage}")
        idx = [s.id for s in stages].index(args.from_stage)
        return stages[idx:]
    return list(stages)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="q4accept")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--stage", default=None,
                    help="comma list, e.g. G0,G2 (single stages)")
    ap.add_argument("--from", dest="from_stage", default=None,
                    help="run this stage and everything after it")
    ap.add_argument("--resume", action="store_true",
                    help="skip stages already passing with the same fingerprint")
    ap.add_argument("--keep-going", action="store_true",
                    help="continue after a failure (default: stop)")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)

    if args.list:
        for s in STAGES:
            gpu = "gpu" if s.requires_gpu else "cpu"
            print(f"{s.id:4s} [{gpu}] {s.timeout_s:7.0f}s  {s.title}")
        return 0

    ctx = build_context(args)
    chosen = select(STAGES, args)
    ckpt = Checkpoint.load(ctx.state_dir / "checkpoint.json")
    fp = {
        "commit": ctx.git_commit,
        "branch": ctx.git_branch,
        "py": str(ctx.py),
        "dtk": os.environ.get("Q4DTK", "/public/software/compiler/dtk-26.04"),
    }
    fresh = ckpt.set_fingerprint(fp)

    print(f"[runner] pid={os.getpid()} repo={ctx.repo}")
    print(f"[runner] commit={ctx.git_commit} branch={ctx.git_branch} "
          f"py={ctx.py}")
    if not fresh and args.resume:
        print("[runner] fingerprint changed - previous passes discarded")

    devs = hw_probe.torch_devices()
    print(f"[runner] visible devices: {len(devs)}")

    results: list[StageResult] = []
    failed = False
    for stage in chosen:
        if args.resume and ckpt.is_passed(stage.id):
            print(f"[{stage.id}] skip (already passed)")
            continue
        if stage.requires_gpu and not devs:
            res = stage.skip(time.time(), "no accelerator on this node")
            print(f"[{stage.id}] SKIP - no accelerator")
            results.append(res)
            continue
        if args.dry:
            print(f"[{stage.id}] dry run, would execute: {stage.title}")
            continue

        print(f"[{stage.id}] start {stage.title} (timeout {stage.timeout_s:.0f}s)")
        t = time.time()
        res = run_with_timeout(stage, ctx)
        ckpt.mark(res)
        results.append(res)
        print(f"[{stage.id}] {res.status.value.upper()} in "
              f"{res.duration_s:.1f}s - {res.detail[:400]}")
        if res.status in (Status.FAIL, Status.ERROR):
            failed = True
            if not args.keep_going:
                print(f"[runner] stopping at {stage.id} (use --keep-going to force)")
                break

    stamp = time.strftime("%Y%m%d-%H%M%S")
    summary = {
        "stamp": stamp,
        "repo": str(ctx.repo),
        "commit": ctx.git_commit,
        "branch": ctx.git_branch,
        "python": ctx.py,
        "dtk": fp["dtk"],
        "device_count": len(devs),
        "devices": devs,
        "selected": [s.id for s in chosen],
        "results": [r.to_dict() for r in results],
        "passed": [r.stage for r in results if r.status is Status.PASS],
        "skipped": [r.stage for r in results if r.status is Status.SKIP],
        "failed": [r.stage for r in results
                   if r.status in (Status.FAIL, Status.ERROR)],
    }
    json_path = ctx.reports_dir / f"acceptance-{stamp}.json"
    md_path = ctx.reports_dir / f"acceptance-{stamp}.md"
    report.write_json(summary, json_path)
    report.write_markdown(summary, md_path)
    print(f"[runner] json  {json_path}")
    print(f"[runner] md    {md_path}")
    print(f"[runner] passed={summary['passed']} skipped={summary['skipped']} "
          f"failed={summary['failed']}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
