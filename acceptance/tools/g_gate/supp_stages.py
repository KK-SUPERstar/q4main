"""Supplementary G9 sub-gates: concurrency sweep, long-run stability, MTP.

These Stage-compatible adapters extend the existing G0-G9 suite with the
dimensions C07 calls for. They deliberately do **not** modify any file under
``acceptance/g0g9/stages``.

Real-card behavior: the sweep/watch attaches to the OpenAI-compatible server
launched by G9. The long-lived client wiring is a real-card follow-up item
(see ``acceptance/reports/real_machine_runbook.md`` -> 待真机项). Until that
lands the stage reports SKIP with an explicit reason rather than a fake PASS;
a SKIP here must never be read as "the concurrency target was met".

In ``--dry-run`` the gate orchestrator injects fixture results directly, so
``run()`` below is only reached on a real node or in direct unit use.
"""
from __future__ import annotations

import time

from acceptance.g0g9.base import Context, Stage, StageResult


class G9Concurrency(Stage):
    """Concurrency sweep: 1/2/4/8/16 concurrent requests, throughput + latency."""

    id = "G9-CONC"
    title = "concurrency sweep 1/2/4/8/16: throughput, TTFT, e2e latency"
    requires_gpu = True
    timeout_s = 1800.0

    def run(self, ctx: Context) -> StageResult:
        t0 = time.time()
        return self.skip(
            t0,
            "待真机验证：并发压测客户端未落地（1/2/4/8/16 并发的吞吐/TTFT/e2e 延迟 "
            "由 perf_collector 在真机窗口采集，见 runbook 待真机项）",
        )


class G9Stability(Stage):
    """Continuous-run stability watch: ~2h, workers alive, no orphan/deadlock."""

    id = "G9-STAB"
    title = "continuous-run stability (~2h): worker liveness, orphan/deadlock watch"
    requires_gpu = True
    timeout_s = 7500.0

    def run(self, ctx: Context) -> StageResult:
        t0 = time.time()
        return self.skip(
            t0,
            "待真机验证：2 小时稳定性守护未落地（Worker 退出/死锁/孤儿进程/OOM 计数 "
            "由 perf_collector 守护循环采集，见 runbook 待真机项）",
        )


class G9Mtp(Stage):
    """MTP acceptance rate and draft-acceptance speedup."""

    id = "G9-MTP"
    title = "MTP acceptance rate and draft speedup"
    requires_gpu = True
    timeout_s = 900.0

    def run(self, ctx: Context) -> StageResult:
        t0 = time.time()
        return self.skip(
            t0,
            "待真机验证：MTP 接受率/加速比采集未落地（接受 token / 起草 token， "
            "见 perf_collector 指标规格与 runbook 待真机项）",
        )
