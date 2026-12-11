"""Crash evidence must be atomic, complete, and honest about the cause."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

from ..crash_guard import CrashGuard

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_enter_exit_records_duration(tmp_path):
    g = CrashGuard(str(tmp_path / "s.json"))
    t = g.enter("MODEL_LOAD")
    g.exit("MODEL_LOAD", started_at=t)
    data = json.loads((tmp_path / "s.json").read_text())
    assert [e["phase"] for e in data["stages"]] == ["enter", "exit"]
    assert data["stages"][1]["dur_s"] >= 0
    assert data["current_stage"] is None


def test_fail_captures_traceback_and_stage(tmp_path):
    g = CrashGuard(str(tmp_path / "s.json"))
    t = g.enter("PROFILE_RUN")
    try:
        raise RuntimeError("boom in profile_run")
    except RuntimeError as e:
        g.fail("PROFILE_RUN", e, started_at=t)
    data = json.loads((tmp_path / "s.json").read_text())
    last = data["stages"][-1]
    assert last["phase"] == "fail"
    assert "RuntimeError: boom in profile_run" in last["error"]
    assert "Traceback" in last["meta"]["traceback"]
    assert g.failed_stage() == "PROFILE_RUN"


def test_snapshot_is_atomic(tmp_path):
    g = CrashGuard(str(tmp_path / "s.json"))
    g.enter("A")
    g.exit("A", started_at=time.time())
    assert os.listdir(tmp_path) == ["s.json"]
    json.loads((tmp_path / "s.json").read_text())


def test_note_is_persisted(tmp_path):
    g = CrashGuard(str(tmp_path / "s.json"))
    g.note("worker_pid", 4321)
    assert json.loads((tmp_path / "s.json").read_text())["notes"]["worker_pid"] == 4321


def test_summary_names_completed_and_failed(tmp_path):
    g = CrashGuard(str(tmp_path / "s.json"))
    t = g.enter("ADMISSION")
    g.exit("ADMISSION", started_at=t)
    t = g.enter("MODEL_LOAD")
    g.exit("MODEL_LOAD", started_at=t)
    t = g.enter("PROFILE_RUN")
    try:
        raise ValueError("nope")
    except ValueError as e:
        g.fail("PROFILE_RUN", e, started_at=t)
    s = g.summary()
    assert s["completed_stages"] == ["ADMISSION", "MODEL_LOAD"]
    assert s["failed_stage"] == "PROFILE_RUN"
    assert s["failure"] == "ValueError: nope"


def test_sigterm_handler_writes_final_snapshot(tmp_path):
    state = tmp_path / "sig.json"
    code = (
        "import sys, time\n"
        f"sys.path.insert(0, {REPO!r})\n"
        "from acceptance.g0g9.crash_guard import CrashGuard\n"
        f"g = CrashGuard({str(state)!r}).install()\n"
        "g.enter('PROFILE_RUN')\n"
        "time.sleep(30)\n"
    )
    p = subprocess.Popen([sys.executable, "-c", code])
    try:
        deadline = time.time() + 15
        while time.time() < deadline:
            if state.exists():
                d = json.loads(state.read_text())
                if d.get("current_stage") == "PROFILE_RUN":
                    break
            time.sleep(0.05)
        p.send_signal(signal.SIGTERM)
        p.wait(timeout=15)
    finally:
        if p.poll() is None:
            p.kill()

    assert p.returncode == 128 + signal.SIGTERM
    data = json.loads(state.read_text())
    assert data["exit_signal"] == signal.SIGTERM
    assert data["reason"] == f"signal:{signal.SIGTERM}"
    assert data["current_stage"] == "PROFILE_RUN"


def test_load_returns_none_for_missing(tmp_path):
    assert CrashGuard(str(tmp_path / "none.json")).load() is None
