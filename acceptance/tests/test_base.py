"""Contract tests: status semantics, timeout enforcement, checkpointing."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from acceptance.g0g9.base import (
    Checkpoint, Context, Stage, StageResult, Status, run_with_timeout,
)


def _ctx(tmp_path: Path) -> Context:
    return Context(
        home=tmp_path, repo=tmp_path, git_commit="abc123", git_branch="main",
        py="/usr/bin/python3", ops_dir=tmp_path / "ops",
        model_dir=tmp_path / "model", port=8001,
        reports_dir=tmp_path / "reports", state_dir=tmp_path / "state",
        evidence_root=tmp_path / "evidence",
    )


class OkStage(Stage):
    id = "GX"
    timeout_s = 5.0

    def run(self, ctx):
        return self.ok(time.time(), "fine", {"k": 1}, str(ctx.evidence_dir("GX")))


class BoomStage(Stage):
    id = "GY"
    timeout_s = 5.0

    def run(self, ctx):
        raise ValueError("deliberate")


class SlowStage(Stage):
    id = "GZ"
    timeout_s = 0.4

    def run(self, ctx):
        time.sleep(5)
        return self.ok(time.time(), "should not reach")


class BadReturn(Stage):
    id = "GW"
    timeout_s = 5.0

    def run(self, ctx):
        return "not a result"


def test_pass_carries_metrics(tmp_path):
    res = run_with_timeout(OkStage(), _ctx(tmp_path))
    assert res.status is Status.PASS
    assert res.metrics == {"k": 1}
    assert res.evidence and Path(res.evidence).is_dir()


def test_exception_becomes_error_with_traceback(tmp_path):
    res = run_with_timeout(BoomStage(), _ctx(tmp_path))
    assert res.status is Status.ERROR
    assert "deliberate" in res.detail
    assert "Traceback" in res.detail


def test_deadline_is_enforced(tmp_path):
    t0 = time.time()
    res = run_with_timeout(SlowStage(), _ctx(tmp_path))
    elapsed = time.time() - t0
    assert res.status is Status.ERROR
    assert "deadline" in res.detail
    assert elapsed < 3.0, f"timeout did not fire promptly: {elapsed:.1f}s"


def test_wrong_return_type_is_an_error(tmp_path):
    res = run_with_timeout(BadReturn(), _ctx(tmp_path))
    assert res.status is Status.ERROR
    assert "not StageResult" in res.detail


def test_result_roundtrips_to_dict():
    r = StageResult("G1", Status.PASS, 1.5, "ok", {"a": 1}, "/tmp/ev")
    d = r.to_dict()
    assert d["status"] == "pass"
    assert d["stage"] == "G1"
    json.dumps(d)  # must be serialisable


def test_checkpoint_marks_and_persists(tmp_path):
    p = tmp_path / "ck.json"
    ck = Checkpoint.load(p)
    assert ck.passed() == []
    ck.mark(StageResult("G0", Status.PASS, 1.0))
    assert ck.is_passed("G0")
    again = Checkpoint.load(p)
    assert again.is_passed("G0")


def test_checkpoint_fail_does_not_mark_passed(tmp_path):
    ck = Checkpoint.load(tmp_path / "ck.json")
    ck.mark(StageResult("G1", Status.FAIL, 1.0, "bad"))
    assert not ck.is_passed("G1")
    assert ck.data["results"]["G1"]["detail"] == "bad"


def test_fingerprint_change_invalidates(tmp_path):
    ck = Checkpoint.load(tmp_path / "ck.json")
    assert ck.set_fingerprint({"commit": "a"}) is True
    ck.mark(StageResult("G0", Status.PASS, 1.0))
    assert ck.is_passed("G0")
    assert ck.set_fingerprint({"commit": "b"}) is False
    assert not ck.is_passed("G0")


def test_same_fingerprint_keeps_state(tmp_path):
    ck = Checkpoint.load(tmp_path / "ck.json")
    ck.set_fingerprint({"commit": "a"})
    ck.mark(StageResult("G0", Status.PASS, 1.0))
    assert ck.set_fingerprint({"commit": "a"}) is True
    assert ck.is_passed("G0")
