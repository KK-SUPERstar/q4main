"""Fault injection: the harness must survive bad stages and say why.

These are the failures that actually happen on a new architecture - a hang in a
collective, a segfault inside dlopen, a stage that returns junk. Each one must
produce an error result with evidence, never a silent pass and never a crash
that loses the report.
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from acceptance.g0g9.base import (
    Context, Stage, StageResult, Status, run_with_timeout,
)


def _ctx(tmp_path: Path) -> Context:
    return Context(
        home=tmp_path, repo=tmp_path, git_commit="c", git_branch="main",
        py="/usr/bin/python3", ops_dir=tmp_path / "ops",
        model_dir=tmp_path / "model", port=8001,
        reports_dir=tmp_path / "r", state_dir=tmp_path / "s",
        evidence_root=tmp_path / "ev")


class Hangs(Stage):
    id = "H1"
    timeout_s = 0.3

    def run(self, ctx):
        time.sleep(10)
        return self.ok(time.time(), "never")


class Raises(Stage):
    id = "H2"
    timeout_s = 5.0

    def run(self, ctx):
        raise RuntimeError("simulated kernel launch failure")


class ReturnsNone(Stage):
    id = "H3"
    timeout_s = 5.0

    def run(self, ctx):
        return None


class ReturnsDict(Stage):
    id = "H4"
    timeout_s = 5.0

    def run(self, ctx):
        return {"status": "pass"}


class EvidenceWriter(Stage):
    id = "H5"
    timeout_s = 10.0

    def run(self, ctx, ):
        ev = ctx.evidence_dir(self.id)
        (ev / "state.txt").write_text("captured before hanging")
        raise MemoryError("out of memory while loading")


def test_hang_becomes_timeout_error_not_a_pass(tmp_path):
    t0 = time.time()
    res = run_with_timeout(Hangs(), _ctx(tmp_path))
    assert res.status is Status.ERROR
    assert "deadline" in res.detail
    assert time.time() - t0 < 3.0


def test_exception_carries_the_original_message(tmp_path):
    res = run_with_timeout(Raises(), _ctx(tmp_path))
    assert res.status is Status.ERROR
    assert "simulated kernel launch failure" in res.detail
    assert "RuntimeError" in res.detail


def test_none_return_is_rejected(tmp_path):
    res = run_with_timeout(ReturnsNone(), _ctx(tmp_path))
    assert res.status is Status.ERROR
    assert "NoneType" in res.detail


def test_dict_return_is_rejected_not_trusted(tmp_path):
    res = run_with_timeout(ReturnsDict(), _ctx(tmp_path))
    assert res.status is Status.ERROR
    assert "not StageResult" in res.detail


def test_evidence_survives_a_stage_crash(tmp_path):
    ctx = _ctx(tmp_path)
    res = run_with_timeout(EvidenceWriter(), ctx)
    assert res.status is Status.ERROR
    dirs = list((tmp_path / "ev").glob("*H5*"))
    assert dirs, "evidence directory was not created"
    assert (dirs[0] / "state.txt").read_text() == "captured before hanging"


def test_timeout_does_not_leak_the_alarm(tmp_path):
    """A second stage must not inherit a pending alarm from the first."""
    from acceptance.g0g9.base import signal
    run_with_timeout(Hangs(), _ctx(tmp_path))
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0.0

    class Quick(Stage):
        id = "H6"
        timeout_s = 5.0

        def run(self, ctx):
            return self.ok(time.time(), "ok")

    res = run_with_timeout(Quick(), _ctx(tmp_path))
    assert res.status is Status.PASS


def test_status_values_are_the_documented_strings():
    assert Status.PASS.value == "pass"
    assert Status.FAIL.value == "fail"
    assert Status.SKIP.value == "skip"
    assert Status.ERROR.value == "error"
