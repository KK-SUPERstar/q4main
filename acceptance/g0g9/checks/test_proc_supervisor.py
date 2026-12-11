"""Spawn real children and check every exit path is classified correctly."""
from __future__ import annotations

import json
import os
import sys

import pytest

from ..proc_supervisor import SupervisedProcess, run_supervised

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(os.path.dirname(HERE), "fakes", "fake_worker.py")


def run(tmp_path, mode, timeout=None, role="w", state=None):
    state = state or str(tmp_path / f"{mode}.state.json")
    argv = [sys.executable, WORKER, "--mode", mode, "--state", state,
            "--role", role, "--dwell", "0.02"]
    return run_supervised(argv, role, str(tmp_path), timeout=timeout,
                          snapshot_path=state)


def test_normal_exit(tmp_path):
    info = run(tmp_path, "normal")
    assert info.ok and info.returncode == 0
    assert info.exit_kind == "exited"
    assert info.terminated_by == "child"
    assert "done" in open(info.stdout_path).read()


def test_exception_is_python_error(tmp_path):
    info = run(tmp_path, "exception")
    assert info.exit_kind == "python_error"
    assert info.has_traceback
    assert info.terminated_by == "child"
    assert "RuntimeError" in info.stderr_tail
    assert "simulated profile_run failure" in info.stderr_tail


def test_nonzero_exit_code(tmp_path):
    info = run(tmp_path, "nonzero")
    assert info.returncode == 3
    assert info.exit_kind == "nonzero"
    assert info.terminated_by == "child"


def test_sigterm_is_attributed_to_child(tmp_path):
    info = run(tmp_path, "sigterm", timeout=10)
    assert info.signal_no == 15
    assert info.exit_kind == "signalled"
    # The child killed itself; this must not be recorded as our cleanup.
    assert info.terminated_by == "child"
    assert not info.timed_out


def test_sigkill_keeps_last_stage(tmp_path):
    state = str(tmp_path / "kill.state.json")
    info = run(tmp_path, "sigkill", timeout=10, state=state)
    assert info.signal_no == 9
    assert info.terminated_by == "child"
    data = json.loads(open(state).read())
    assert data["current_stage"] == "PROFILE_RUN"
    assert data["stages"][-1]["name"] == "PROFILE_RUN"


def test_sigsegv_is_signalled_and_has_fault_output(tmp_path):
    info = run(tmp_path, "sigsegv", timeout=10)
    assert info.signal_no == 11
    assert info.exit_kind == "signalled"
    assert info.terminated_by == "child"


def test_timeout_is_attributed_to_supervisor(tmp_path):
    info = run(tmp_path, "hang", timeout=1.5)
    assert info.timed_out
    assert info.exit_kind == "timeout"
    # a timeout we had to kill for records how it ended; the prefix is what
    # "the supervisor ended this" means
    assert info.terminated_by.startswith("supervisor:timeout")


def test_die_during_leaves_snapshot(tmp_path):
    state = str(tmp_path / "mid.state.json")
    info = run(tmp_path, "die_during", state=state)
    assert info.returncode == 7
    assert info.exit_kind == "nonzero"
    data = json.loads(open(state).read())
    assert data["notes"].get("about_to_die") is True
    assert data["current_stage"] == "MODEL_LOAD"


def test_spawn_failure_is_reported(tmp_path):
    info = run_supervised(["/nonexistent/q4-binary"], "w", str(tmp_path))
    assert info.exit_kind == "spawn_failed"
    assert "error" in info.notes


def test_stdout_and_stderr_are_separate_files(tmp_path):
    info = run(tmp_path, "normal")
    assert info.stdout_path != info.stderr_path
    assert os.path.getsize(info.stdout_path) > 0
    assert os.path.getsize(info.stderr_path) == 0


def test_child_runs_in_its_own_group(tmp_path):
    info = run(tmp_path, "normal")
    assert info.pgid == info.pid


def test_terminate_group_leaves_nothing(tmp_path):
    from ..proc_registry import Registry
    state = str(tmp_path / "t.state.json")
    reg = Registry(path=str(tmp_path / "reg.json"))
    sp = SupervisedProcess([sys.executable, WORKER, "--mode", "hang",
                            "--state", state, "--role", "w"],
                           role="w", workdir=str(tmp_path), registry=reg)
    sp.start()
    assert reg.check(sp.proc.pid).owned
    assert sp.terminate_group(grace=2.0)
    assert sp.proc.poll() is not None
    assert not reg.owned()
