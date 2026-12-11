"""Process cleanup tests. Nothing here signals a real process."""
from __future__ import annotations

import pytest

from .. import proc_guard


def test_find_requires_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(proc_guard, "_uid", lambda pid, proc_root="/proc": 1000)
    monkeypatch.setattr(proc_guard, "_pgid", lambda pid: pid)
    cmds = {101: "python acceptance/g0g9/procs/model_probe.py --model x",
            102: "python /opt/train.py", 103: "vim notes.txt"}
    monkeypatch.setattr(proc_guard, "_cmdline", lambda pid, proc_root="/proc": cmds.get(pid, ""))
    for pid in cmds:
        (tmp_path / str(pid)).mkdir()
    found = proc_guard.find_task_procs(proc_root=str(tmp_path), uid=1000)
    assert [f["pid"] for f in found] == [101]


def test_find_respects_uid(tmp_path, monkeypatch):
    monkeypatch.setattr(proc_guard, "_uid", lambda pid, proc_root="/proc": 2000)
    monkeypatch.setattr(proc_guard, "_cmdline",
                        lambda pid, proc_root="/proc": "python acceptance/g0g9 model_probe.py")
    monkeypatch.setattr(proc_guard, "_pgid", lambda pid: pid)
    (tmp_path / "201").mkdir()
    assert proc_guard.find_task_procs(proc_root=str(tmp_path), uid=1000) == []


def test_find_excludes_self(tmp_path, monkeypatch):
    monkeypatch.setattr(proc_guard, "_uid", lambda pid, proc_root="/proc": 1000)
    monkeypatch.setattr(proc_guard, "_cmdline",
                        lambda pid, proc_root="/proc": "run_acceptance.sh --stage G8")
    monkeypatch.setattr(proc_guard, "_pgid", lambda pid: pid)
    (tmp_path / "301").mkdir()
    found = proc_guard.find_task_procs(proc_root=str(tmp_path), uid=1000,
                                       exclude={301})
    assert found == []


def test_kill_escalates_after_grace():
    alive = {55: True}
    sent = []

    def fake_alive(p):
        return alive.get(p, False)

    monkeypatch_kill = None
    import os, signal
    original = os.kill

    def fake_kill(pid, sig):
        sent.append((pid, sig.name))
        if sig == signal.SIGKILL:
            alive[pid] = False

    os.kill = fake_kill
    try:
        rep = proc_guard.kill_pids([55], grace=0, sleep=lambda s: None,
                                   alive=fake_alive)
    finally:
        os.kill = original
    assert ("55", ) != ()
    assert sent[0] == (55, "SIGTERM")
    assert (55, "SIGKILL") in sent
    assert rep["killed"] == [55]


def test_kill_is_idempotent():
    rep = proc_guard.kill_pids([999999], grace=0, sleep=lambda s: None)
    assert rep["gone"] == [999999]
    assert rep["errors"] == []


def test_cleanup_dry_run_touches_nothing(monkeypatch):
    monkeypatch.setattr(proc_guard, "find_task_procs",
                        lambda markers, exclude=(): [{"pid": 7, "pgid": 7, "cmd": "x"}])
    called = {"k": False}
    monkeypatch.setattr(proc_guard, "kill_pids",
                        lambda *a, **k: called.update(k=True))
    out = proc_guard.cleanup_task(dry=True, allow_marker_fallback=True)
    assert out["mode"] == "marker-fallback"
    assert out["found"] and out["killed"] is None
    assert called["k"] is False


def test_cleanup_kills_only_found(monkeypatch):
    monkeypatch.setattr(proc_guard, "find_task_procs",
                        lambda markers, exclude=(): [{"pid": 8, "pgid": 8, "cmd": "y"}])
    seen = {}

    def fake_kill(pids, grace=10.0, sleep=None):
        seen["pids"] = list(pids)
        return {"termed": list(pids), "killed": [], "gone": [],
                "errors": [], "still_alive": []}

    monkeypatch.setattr(proc_guard, "kill_pids", fake_kill)
    out = proc_guard.cleanup_task(allow_marker_fallback=True)
    assert seen["pids"] == [8]
    assert out["killed"]["termed"] == [8]


def test_cleanup_without_registry_is_disabled(monkeypatch):
    """No registry and no opt-in means nothing is scanned or signalled.

    This default is why the legacy assertions had to change; it is a safety
    property worth pinning rather than an inconvenience to work around.
    """
    called = {"find": False, "kill": False}
    monkeypatch.setattr(proc_guard, "find_task_procs",
                        lambda *a, **k: called.update(find=True) or [])
    monkeypatch.setattr(proc_guard, "kill_pids",
                        lambda *a, **k: called.update(kill=True))
    out = proc_guard.cleanup_task()
    assert out["mode"] == "disabled" and out["result"] is None
    assert called == {"find": False, "kill": False}


def test_wait_vram_released_times_out():
    seq = iter([50.0, 51.0, 52.0])
    ok, last, waited = proc_guard.wait_vram_released(
        lambda: [next(seq)], 60.0, timeout=0, sleep=lambda s: None,
        clock=iter([0, 1, 2]).__next__)
    assert ok is False


def test_wait_vram_released_succeeds():
    ok, free, waited = proc_guard.wait_vram_released(
        lambda: [60.5], 60.0, timeout=10, interval=0, sleep=lambda s: None,
        clock=iter([0, 0.1, 0.1]).__next__)
    assert ok is True and free == [60.5]


def test_no_bulk_kill_in_source():
    import inspect
    src = inspect.getsource(proc_guard).lower()
    for bad in ("pkill", "killall", "subprocess."):
        assert bad not in src
