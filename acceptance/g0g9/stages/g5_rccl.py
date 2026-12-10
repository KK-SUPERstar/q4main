"""G5 - dual-card collective communication over RCCL.

Launches two real processes, because a collective needs two address spaces;
running it inside one process would test nothing about the actual transport.
Both ranks must report success and agree on the gathered values, otherwise the
stage fails even if each rank individually returned 0.
"""
from __future__ import annotations

import json
import time

from ..base import Context, Stage, StageResult
from .. import mproc

PROBE_TIMEOUT = 180.0


class G5Rccl(Stage):
    id = "G5"
    title = "dual-card RCCL collectives (all_reduce, all_gather, barrier)"
    requires_gpu = True
    timeout_s = 240.0

    def run(self, ctx: Context) -> StageResult:
        t0 = time.time()
        ev = ctx.evidence_dir(self.id)
        script = ctx.repo / "acceptance" / "g0g9" / "procs" / "rccl_probe.py"
        if not script.is_file():
            return self.fail(t0, f"probe script missing: {script}",
                             {}, str(ev))

        addr = mproc.pick_addr(29500)
        (ev / "launch.txt").write_text(
            f"cmd: {ctx.py} {script} --world-size 2\naddr: {addr}\n")
        results, logs = mproc.run_ranks(
            ctx.py, script, 2, PROBE_TIMEOUT, ev / "ranks", addr)
        (ev / "ranks.json").write_text(json.dumps(
            {"results": results, "logs": logs}, indent=2, ensure_ascii=False))

        problems = []
        for r, res in enumerate(results):
            if res is None:
                problems.append(f"rank {r} produced no result (see logs)")
                continue
            if res.get("status") != "ok":
                problems.append(f"rank {r} status={res.get('status')} "
                                f"{res.get('error', '')}")
        if problems:
            return self.fail(t0, "; ".join(problems),
                             {"results": results}, str(ev))

        if not all(r.get("all_gather_ok") for r in results):
            return self.fail(t0, "all_gather returned wrong values",
                             {"results": results}, str(ev))
        if not all(r.get("all_reduce_ok") for r in results):
            return self.fail(t0, "all_reduce sum mismatch",
                             {"results": results}, str(ev))

        sizes = results[0].get("sizes") or {}
        backends = {r.get("backend") for r in results}
        if backends != {"nccl"}:
            return self.fail(t0, f"backend not nccl: {backends}",
                             {"results": results}, str(ev))

        summary = {
            "backend": results[0].get("backend"),
            "nccl_version": results[0].get("nccl_version"),
            "devices": [r.get("device") for r in results],
            "arches": [r.get("arch") for r in results],
            "sizes": sizes,
            "all_gather": results[0].get("all_gather"),
        }
        (ev / "rccl.json").write_text(json.dumps(summary, indent=2))
        best = sizes.get("256MB") or {}
        return self.ok(
            t0,
            f"RCCL {summary['nccl_version']} over 2 cards, "
            f"256MB all_reduce {best.get('median_ms')}ms "
            f"{best.get('bus_gbps')} GB/s",
            summary, str(ev))
