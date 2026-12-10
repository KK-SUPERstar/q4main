"""Cleanup must hit this task's processes and nothing else.

These tests deliberately include the nastiest case: a registry that names the
pytest process itself. If protection failed, the test runner would be killed, so
the dry plan is asserted empty before anything is actually signalled.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from .. import proc_guard
from ..proc_registry import Registry
from ..proc_supervisor import SupervisedProcess

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(os.path.dirname(HERE), "fakes", "fake_worker.py")


def test_protected_markers():
    for cmd in ("python -m pytest acceptance", "bash run_acceptance.sh --stage G8",
                "/opt/doubao/agent_mode/run", "sshd: user@pts/1"):
        assert proc_guard.is_protected(cmd), cmd
    assert not proc_guard.is_protected("python acceptance/g0g9/procs/model_probe.py")


def test_task_markers_exclude_runner():
    assert "run_acceptance.sh" not in proc_guard.TASK_MARKERS


def test_pytest_itself_is_refused(tmp_path):
    reg = Registry(path=str(tmp_path / "r.json"))
    reg.register(os.getpid(), "self")
    dry = proc_guard.cleanup_owned(reg, dry=True)
    assert dry["plan"] == []
    assert dry["refused"] and dry["refused"][0]["reason"] == "protected"

    real = proc_guard.cleanup_owned(reg, grace=0.2)
    assert real["plan"] == []
    assert os.getpid() > 0  # still alive


def test_no_registry_means_no_action(tmp_path):
    out = proc_guard.cleanup_task(registry=None)
    assert out["mode"] == "disabled"
    assert out["result"] is None


def test_marker_fallback_excludes_ancestors(tmp_path, monkeypatch):
    seen = {}

    def fake_finder(markers, exclude=()):
        seen["exclude"] = set(exclude)
        return []

    out = proc_guard.cleanup_task(registry=None, allow_marker_fallback=True,
                                  finder=fake_finder)
    assert out["mode"] == "marker-fallback"
    assert os.getpid() in seen["exclude"]


def test_registered_child_is_killed(tmp_path):
    reg = Registry(path=str(tmp_path / "r.json"))
    sp = SupervisedProcess([sys.executable, WORKER, "--mode", "hang",
                            "--state", str(tmp_path / "s.json"), "--role", "w"],
                           role="w", workdir=str(tmp_path), registry=reg)
    sp.start()
    try:
        assert reg.check(sp.proc.pid).owned
        out = proc_guard.cleanup_owned(reg, grace=3.0)
        assert out["signalled"], out
        assert out["still_alive"] == []
        time.sleep(0.2)
        assert sp.proc.poll() is not None
    finally:
        sp.terminate_group(grace=2.0)


def test_unregistered_process_survives(tmp_path):
    """A process we never started is none of our business."""
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                             start_new_session=True)
    sp = None
    try:
        reg = Registry(path=str(tmp_path / "r.json"))
        sp = SupervisedProcess([sys.executable, WORKER, "--mode", "hang",
                                "--state", str(tmp_path / "s.json"), "--role", "w"],
                               role="w", workdir=str(tmp_path), registry=reg)
        sp.start()
        proc_guard.cleanup_owned(reg, grace=3.0)
        assert other.poll() is None, "cleanup killed an unrelated process"
    finally:
        if sp is not None:
            sp.terminate_group(grace=2.0)
        other.kill()
        other.wait(timeout=10)


def test_reused_pid_is_not_signalled(tmp_path, monkeypatch):
    reg = Registry(path=str(tmp_path / "r.json"))
    sp = SupervisedProcess([sys.executable, WORKER, "--mode", "hang",
                            "--state", str(tmp_path / "s.json"), "--role", "w"],
                           role="w", workdir=str(tmp_path), registry=reg)
    sp.start()
    # Pretend the pid now belongs to something else.
    rec = reg.records[sp.proc.pid]
    rec.starttime = rec.starttime + 12345
    out = proc_guard.cleanup_owned(reg, grace=0.5)
    assert out["plan"] == []
    assert sp.proc.poll() is None
    sp.terminate_group(grace=2.0)


def test_fallback_skips_protected_process(tmp_path):
    marker = "run_acceptance.sh"
    p = subprocess.Popen(["bash", "-c", f"exec -a {marker} sleep 30"],
                         start_new_session=True)
    try:
        time.sleep(0.2)
        found = proc_guard.find_task_procs(markers=(marker,))
        assert all(x["pid"] != p.pid for x in found)
        assert p.poll() is None
    finally:
        p.kill()
        p.wait(timeout=10)


def test_wait_vram_released_polls_until_enough():
    seq = iter([10.0, 40.0, 61.0])
    ok, last, waited = proc_guard.wait_vram_released(
        lambda: [next(seq)], 60.0, timeout=30, interval=0,
        sleep=lambda s: None, clock=iter([0, 1, 2, 3]).__next__)
    assert ok and last == [61.0]


def test_wait_vram_released_gives_up():
    ok, last, waited = proc_guard.wait_vram_released(
        lambda: [10.0], 60.0, timeout=0, interval=0, sleep=lambda s: None,
        clock=iter([0, 1]).__next__)
    assert not ok
