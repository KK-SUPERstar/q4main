"""G6 - Worker-side independent initialisation.

Proves a worker process can build vLLM's distributed environment and its
tensor-parallel group on its own card, and that the group carries traffic.
Weights are not touched here; that is G8, so a failure here is unambiguously a
process/parallel-state problem rather than an OOM.
"""
from __future__ import annotations

import json
import time

from ..base import Context, Stage, StageResult
from .. import mproc

PROBE_TIMEOUT = 240.0


class G6Worker(Stage):
    id = "G6"
    title = "worker init: distributed env + TP group on each card"
    requires_gpu = True
    timeout_s = 300.0

    def run(self, ctx: Context) -> StageResult:
        t0 = time.time()
        ev = ctx.evidence_dir(self.id)
        script = ctx.repo / "acceptance" / "g0g9" / "procs" / "worker_probe.py"
        if not script.is_file():
            return self.fail(t0, f"probe script missing: {script}", {}, str(ev))

        addr = mproc.pick_addr(29600)
        results, logs = mproc.run_ranks(
            ctx.py, script, 2, PROBE_TIMEOUT, ev / "ranks", addr,
            extra=["--model", str(ctx.model_dir)])
        (ev / "ranks.json").write_text(json.dumps(
            {"results": results, "logs": logs}, indent=2, ensure_ascii=False))

        problems = []
        for r, res in enumerate(results):
            if res is None:
                problems.append(f"rank {r} produced no result: "
                                f"{logs.get(r, {}).get('log', '')[-400:]}")
                continue
            if res.get("status") != "ok":
                problems.append(f"rank {r} status={res.get('status')} "
                                f"{res.get('error', '')}")
        if problems:
            return self.fail(t0, "; ".join(problems),
                             {"results": results}, str(ev))

        for r, res in enumerate(results):
            if res.get("tp_size") != 2:
                problems.append(f"rank {r} tp_size={res.get('tp_size')}")
            if res.get("tp_rank") != r:
                problems.append(f"rank {r} tp_rank={res.get('tp_rank')}")
            if not res.get("tp_all_reduce_ok"):
                problems.append(
                    f"rank {r} tp all_reduce={res.get('tp_all_reduce_value')}")
        if problems:
            return self.fail(t0, "; ".join(problems),
                             {"results": results}, str(ev))

        summary = {
            "vllm_version": results[0].get("vllm_version"),
            "tp_size": results[0].get("tp_size"),
            "tp_ranks": [r.get("tp_rank") for r in results],
            "devices": [r.get("device") for r in results],
            "dist_initialized": [r.get("dist_initialized") for r in results],
        }
        (ev / "worker.json").write_text(json.dumps(summary, indent=2))
        return self.ok(
            t0,
            f"vLLM {summary['vllm_version']}: 2 workers joined TP2, "
            f"tp all_reduce exact",
            summary, str(ev))
