"""Runner behaviour: selection, fail-fast, skip-on-no-device, resume.

The real STAGES list is replaced with fakes so these tests say nothing about
whether the GPU stages work - only whether the runner drives them correctly.
"""
from __future__ import annotations

import argparse
import json
import time

import pytest

from acceptance.g0g9 import runner
from acceptance.g0g9.base import Context, Stage, Status


class FakeStage(Stage):
    requires_gpu = False
    timeout_s = 5.0
    status = Status.PASS

    def __init__(self, sid, status=Status.PASS):
        self.id = sid
        self.status = status
        self.calls = 0

    def run(self, ctx):
        self.calls += 1
        if self.status is Status.PASS:
            return self.ok(time.time(), "ok")
        return self.fail(time.time(), "forced failure")


class FakeGpuStage(FakeStage):
    requires_gpu = True


def _args(**kw):
    base = dict(repo=None, stage=None, from_stage=None, resume=False,
                keep_going=False, port=8001, dry=False, list=False)
    base.update(kw)
    return argparse.Namespace(**base)


def _context(tmp_path) -> Context:
    for d in ("state", "reports", "evidence"):
        (tmp_path / "acceptance" / d).mkdir(parents=True, exist_ok=True)
    return Context(
        home=tmp_path, repo=tmp_path / "repo", git_commit="c1",
        git_branch="main", py="/usr/bin/python3",
        ops_dir=tmp_path / "ops", model_dir=tmp_path / "model", port=8001,
        reports_dir=tmp_path / "acceptance" / "reports",
        state_dir=tmp_path / "acceptance" / "state",
        evidence_root=tmp_path / "acceptance" / "evidence")


@pytest.fixture
def fake_suite(monkeypatch):
    g0, g1, g2 = FakeStage("G0"), FakeStage("G1"), FakeStage("G2")
    monkeypatch.setattr(runner, "STAGES", [g0, g1, g2])
    monkeypatch.setattr(runner, "BY_ID", {"G0": g0, "G1": g1, "G2": g2})
    return g0, g1, g2


def test_select_single_stage(fake_suite):
    chosen = runner.select(runner.STAGES, _args(stage="G1"))
    assert [s.id for s in chosen] == ["G1"]


def test_select_comma_list(fake_suite):
    chosen = runner.select(runner.STAGES, _args(stage="G0,G2"))
    assert [s.id for s in chosen] == ["G0", "G2"]


def test_select_from_stage(fake_suite):
    chosen = runner.select(runner.STAGES, _args(from_stage="G1"))
    assert [s.id for s in chosen] == ["G1", "G2"]


def test_select_unknown_stage_exits(fake_suite):
    with pytest.raises(SystemExit):
        runner.select(runner.STAGES, _args(stage="G9"))


def test_fail_fast_stops_after_first_failure(fake_suite, monkeypatch, tmp_path):
    g0, g1, g2 = fake_suite
    g1.status = Status.FAIL
    monkeypatch.setattr(runner, "build_context", lambda a: _context(tmp_path))
    monkeypatch.setattr(runner.hw_probe, "torch_devices", lambda: [])

    rc = runner.main(["--repo", str(tmp_path / "repo")])
    assert rc == 1
    assert g0.calls == 1 and g1.calls == 1
    assert g2.calls == 0, "runner continued past a failure without --keep-going"


def test_keep_going_runs_rest(fake_suite, monkeypatch, tmp_path):
    g0, g1, g2 = fake_suite
    g1.status = Status.FAIL
    monkeypatch.setattr(runner, "build_context", lambda a: _context(tmp_path))
    monkeypatch.setattr(runner.hw_probe, "torch_devices", lambda: [])

    rc = runner.main(["--repo", str(tmp_path / "repo"), "--keep-going"])
    assert rc == 1
    assert g2.calls == 1


def test_all_pass_returns_zero(fake_suite, monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "build_context", lambda a: _context(tmp_path))
    monkeypatch.setattr(runner.hw_probe, "torch_devices", lambda: [])
    assert runner.main(["--repo", str(tmp_path / "repo")]) == 0


def test_gpu_stage_skipped_without_device(fake_suite, monkeypatch, tmp_path):
    g0, g1, g2 = fake_suite
    gpu = FakeGpuStage("G1")
    monkeypatch.setattr(runner, "STAGES", [g0, gpu, g2])
    monkeypatch.setattr(runner, "BY_ID", {"G0": g0, "G1": gpu, "G2": g2})
    monkeypatch.setattr(runner, "build_context", lambda a: _context(tmp_path))
    monkeypatch.setattr(runner.hw_probe, "torch_devices", lambda: [])

    rc = runner.main(["--repo", str(tmp_path / "repo")])
    assert rc == 0
    assert gpu.calls == 0, "GPU stage must not execute on a CPU node"
    report_files = list((tmp_path / "acceptance" / "reports").glob("*.json"))
    assert report_files
    data = json.loads(report_files[0].read_text())
    assert "G1" in data["skipped"]


def test_resume_skips_passed(fake_suite, monkeypatch, tmp_path):
    g0, g1, g2 = fake_suite
    ctx = _context(tmp_path)
    monkeypatch.setattr(runner, "build_context", lambda a: ctx)
    monkeypatch.setattr(runner.hw_probe, "torch_devices", lambda: [])

    runner.main(["--repo", str(tmp_path / "repo"), "--stage", "G0"])
    assert g0.calls == 1

    runner.main(["--repo", str(tmp_path / "repo"), "--stage", "G0,G1", "--resume"])
    assert g0.calls == 1, "resume re-ran a stage that had already passed"
    assert g1.calls == 1


def test_report_written_on_every_run(fake_suite, monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "build_context", lambda a: _context(tmp_path))
    monkeypatch.setattr(runner.hw_probe, "torch_devices", lambda: [])
    runner.main(["--repo", str(tmp_path / "repo")])
    assert list((tmp_path / "acceptance" / "reports").glob("*.md"))
    assert list((tmp_path / "acceptance" / "reports").glob("*.json"))


def test_dry_run_executes_nothing(fake_suite, monkeypatch, tmp_path):
    g0, g1, g2 = fake_suite
    monkeypatch.setattr(runner, "build_context", lambda a: _context(tmp_path))
    monkeypatch.setattr(runner.hw_probe, "torch_devices", lambda: [])
    runner.main(["--repo", str(tmp_path / "repo"), "--dry"])
    assert g0.calls == 0 and g1.calls == 0 and g2.calls == 0
