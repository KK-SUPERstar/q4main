"""Startup orchestration.

Order is enforced by the phase machine, not by hope: env gate, hardware gate,
spawn, wait for health, serve. A dead child is noticed in the worker_init
phase instead of being waited on for two hours.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from . import envcheck, evidence, hwcheck, proc
from .state import Phase, StateMachine


@dataclass
class Controller:
    spec: envcheck.EnvSpec
    expected_arch: str = "gfx936"
    expected_count: int = 2
    health_url: str = "http://127.0.0.1:8001/health"
    evidence_dir: str = "evidence"
    sm: StateMachine = field(default_factory=StateMachine)
    sup: proc.Supervisor = field(default_factory=proc.Supervisor)
    env_results: List[envcheck.CheckResult] = field(default_factory=list)
    last_evidence: Optional[str] = None
    _log_path: Optional[str] = None
    _pgid: Optional[int] = None

    # ---------- gates ----------
    def preflight(self, *, skip_hw: bool = False) -> bool:
        self.sm.transition(Phase.ENV_CHECK, "env gate")
        self.env_results = envcheck.run_all(self.spec, self.expected_arch)
        if not envcheck.passed(self.env_results):
            self._fail("env gate blocked", Phase.ENV_CHECK)
            return False
        try:
            self.sm.transition(Phase.HW_CHECK, "hw gate")
        except Exception:
            return False
        if skip_hw:
            return True
        try:
            hwcheck.require(self.expected_arch, self.expected_count)
        except Exception as e:
            self._fail(f"hw gate: {e}", Phase.HW_CHECK)
            return False
        return True

    # ---------- lifecycle ----------
    def start(self, argv: Sequence[str], *, env=None, log_path: Optional[str] = None,
              ready_timeout: Optional[float] = None, poll: float = 0.2) -> bool:
        self._log_path = log_path
        self.sm.transition(Phase.STARTING, "spawn")
        try:
            child = self.sup.spawn("vllm", list(argv), env=env, log_path=log_path)
        except Exception as e:
            self._fail(f"spawn failed: {e}", Phase.STARTING)
            return False
        self._pgid = child.pgid
        self.sm.transition(Phase.WORKER_INIT, "waiting for health")

        budget = ready_timeout
        if budget is None:
            budget = self.sm.budget() or 900.0
        deadline = time.time() + budget

        while True:
            if child.popen.poll() is not None:
                self._fail(
                    f"child exited rc={child.popen.returncode} during worker_init",
                    Phase.WORKER_INIT,
                )
                return False
            if self._health_ok():
                self.sm.transition(Phase.READY, "health 200")
                self.sm.transition(Phase.SERVING, "serving")
                return True
            if time.time() > deadline:
                self._fail(f"health not ready within {budget:.0f}s", Phase.WORKER_INIT)
                return False
            time.sleep(poll)

    def stop(self, *, grace: float = 5.0) -> bool:
        if self.sm.phase in (Phase.STOPPED,):
            return True
        if self.sm.can(Phase.STOPPING):
            self.sm.transition(Phase.STOPPING, "teardown")
        try:
            for name in list(self.sup.children):
                self.sup.teardown(name, grace=grace)
        except Exception as e:
            self._fail(f"teardown error: {e}", Phase.STOPPING)
            return False
        self.sm.transition(Phase.STOPPED, "clean")
        return True

    # ---------- internals ----------
    def _health_ok(self) -> bool:
        try:
            with urllib.request.urlopen(self.health_url, timeout=2) as r:
                return 200 <= r.status < 300
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def _fail(self, reason: str, phase: Phase) -> None:
        try:
            if self.sm.phase is not Phase.FAILED:
                self.sm.fail(reason)
        except Exception:
            pass
        pgids = [self._pgid] if self._pgid else []
        logs = [self._log_path] if self._log_path else []
        self.last_evidence = evidence.collect(
            self.evidence_dir,
            reason=reason,
            phase_trail=self.sm.trail(),
            pgids=[p for p in pgids if p],
            log_paths=[l for l in logs if l],
            extra={"failed_phase": phase.value},
        )
        try:
            for name in list(self.sup.children):
                self.sup.teardown(name, grace=2.0)
        except Exception:
            pass

    def report(self) -> str:
        lines = [f"PHASE: {self.sm.phase.value}", f"TRAIL: {self.sm.trail()}"]
        if self.env_results:
            lines.append(envcheck.format_report(self.env_results))
        if self.last_evidence:
            lines.append(f"EVIDENCE: {self.last_evidence}")
        return "\n".join(lines)
