"""Ownership is (pid, starttime) or it is a guess.

Each test here pins one way the old cmdline-based reasoning answered wrongly:

* a reused pid is a stranger, whatever it is running;
* a zombie has no argv and is still ours to reap;
* an unreadable /proc entry is not evidence that anything left;
* a `bash -c` wrapper around our own worker is ours, so protecting every shell
  stranded it;
* the runner itself is an ancestor, so it is never a target even when a
  corrupted registry names it.

The fakes write a real /proc-shaped tree, so the parsing that runs in
production is the parsing under test.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from .. import gpu_gate, proc_guard, proc_identity
from ..proc_registry import Registry

HERE = os.path.dirname(os.path.abspath(__file__))
FAKES = os.path.join(os.path.dirname(HERE), "fakes")
WORKER = os.path.join(FAKES, "fake_worker.py")


def fake_proc(root: Path, pid: int, state="R", ppid=1, starttime=1000,
              pgid=None, sid=None, cmd=b"python worker.py\0"):
    d = root / str(pid)
    d.mkdir(parents=True, exist_ok=True)
    pgid = pid if pgid is None else pgid
    sid = pid if sid is None else sid
    fields = [state, str(ppid), str(pgid), str(sid)] + ["0"] * 15 + [str(starttime)]
    (d / "stat").write_text(f"{pid} (a worker) " + " ".join(fields))
    if cmd is not None:
        (d / "cmdline").write_bytes(cmd)
    return d


def test_matching_starttime_is_the_same_process(tmp_path):
    fake_proc(tmp_path, 500)
    assert proc_identity.verdict(500, 1000, str(tmp_path)) == proc_identity.SAME
    assert proc_identity.same(500, 1000, str(tmp_path))


def test_different_starttime_is_a_reused_pid(tmp_path):
    fake_proc(tmp_path, 500, starttime=2000)
    assert proc_identity.verdict(500, 1000, str(tmp_path)) == proc_identity.REUSED


def test_absent_entry_is_gone(tmp_path):
    assert proc_identity.verdict(500, 1000, str(tmp_path)) == proc_identity.GONE


def test_zombie_is_not_gone(tmp_path):
    fake_proc(tmp_path, 500, state="Z", cmd=None)
    assert proc_identity.verdict(500, 1000, str(tmp_path)) == proc_identity.ZOMBIE


def test_unreadable_is_unknown_not_gone(tmp_path, monkeypatch):
    """hidepid or a transient EACCES must not read as 'it left'."""

    def deny(*a, **k):
        raise PermissionError(13, "denied")

    monkeypatch.setattr(proc_identity, "read", deny)
    assert proc_identity.verdict(500, 1000, str(tmp_path)) == proc_identity.UNKNOWN


def test_signal_refused_for_reused_gone_and_zombie(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(proc_identity, "_send", lambda pid, sig: sent.append(pid))

    fake_proc(tmp_path, 501, starttime=2000)          # reused
    fake_proc(tmp_path, 502, state="Z", cmd=None)     # zombie
    # 503: absent
    for pid in (501, 502, 503):
        ok, how, why = proc_identity.signal_same(pid, 1000, 15, str(tmp_path))
        assert ok is False, pid
        assert why in (proc_identity.REUSED, proc_identity.ZOMBIE, proc_identity.GONE)
    assert sent == []


def test_group_signal_needs_the_leader(tmp_path, monkeypatch):
    fake_proc(tmp_path, 600, pgid=600, sid=600)
    calls = []
    monkeypatch.setattr(os, "killpg", lambda pg, sig: calls.append((pg, sig)))
    monkeypatch.setattr(os, "getpgid", lambda pid: 600)

    # Wrong recorded pgid: refuse.
    ok, _, why = proc_identity.group_signal_same(600, 1000, 700, 15, str(tmp_path))
    assert not ok and why == "not the group leader"

    # Leader still matches and is the group id: allowed.
    ok, how, _ = proc_identity.group_signal_same(600, 1000, 600, 15, str(tmp_path))
    assert ok and how == "pgid"
    assert calls == [(600, 15)]


def test_empty_cmdline_child_is_a_zombie_and_gets_reaped(tmp_path):
    """The regression: empty argv used to be bucketed as gone, so it was never reaped."""
    p = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    deadline = time.time() + 10
    while time.time() < deadline:
        if proc_identity.state(p.pid) == "Z":
            break
        time.sleep(0.01)
    reg = Registry(path=str(tmp_path / "r.json"))
    reg.register(p.pid, "w")
    out = proc_guard.cleanup_owned(reg, grace=0.2)
    assert out["gone"] == [], out
    assert out["zombie"] and out["zombie"][0]["pid"] == p.pid
    assert out["zombie"][0]["reaped"] is True
    p.wait(timeout=5)


def test_bash_wrapped_worker_is_still_ours(tmp_path):
    """argv starts with bash; identity says it is ours; it must die."""
    p = subprocess.Popen(["bash", "-c", "sleep 30"], start_new_session=True)
    try:
        time.sleep(0.2)
        reg = Registry(path=str(tmp_path / "r.json"))
        reg.register(p.pid, "w")
        out = proc_guard.cleanup_owned(reg, grace=3.0)
        assert out["refused"] == [], out
        assert [i["pid"] for i in out["plan"]] == [p.pid]
        p.wait(timeout=10)
    finally:
        if p.poll() is None:
            p.kill()


def test_ancestor_is_refused_even_if_registered(tmp_path):
    reg = Registry(path=str(tmp_path / "r.json"))
    reg.register(os.getpid(), "self")
    out = proc_guard.cleanup_owned(reg, dry=True)
    assert out["plan"] == []
    assert out["refused"][0]["reason"] == "protected"
    assert out["refused"][0]["detail"] == "ancestor of the runner"


def test_reused_pid_is_reported_not_killed(tmp_path):
    p = subprocess.Popen([sys.executable, WORKER, "--mode", "hang",
                          "--state", str(tmp_path / "s.json"), "--role", "w"],
                         start_new_session=True)
    try:
        time.sleep(0.4)
        reg = Registry(path=str(tmp_path / "r.json"))
        reg.register(p.pid, "w")
        reg.records[p.pid].starttime += 424242
        out = proc_guard.cleanup_owned(reg, grace=0.3)
        assert out["plan"] == []
        assert out["gone"] and out["gone"][0]["reason"] == proc_identity.REUSED
        assert p.poll() is None
    finally:
        p.kill()
        p.wait(timeout=10)


def test_scan_without_registry_claims_nothing(tmp_path, monkeypatch):
    """A marker in argv is a hint, never ownership."""
    fake_proc(tmp_path, 700, cmd=b"python acceptance/g0g9/procs/model_probe.py\0")
    monkeypatch.setattr(gpu_gate, "_holds_gpu", lambda pid: True)
    procs = gpu_gate.scan_gpu_procs(proc_root=str(tmp_path))
    assert procs and procs[0].pid == 700
    assert procs[0].marker_match is True
    assert procs[0].belongs_to_task is False
    assert procs[0].starttime == 1000


def test_admission_refuses_a_suspect_without_claiming_it():
    p = gpu_gate.GpuProc(pid=91, user="1000", vram_mib=100,
                         cmd="python model_probe.py", marker_match=True,
                         belongs_to_task=False)
    cards = []
    for i in range(2):
        cards.append(gpu_gate.CardState(
            index=i, name="BW", arch="gfx936:sramecc+:xnack-", cu=80,
            total_gib=63.98, free_gib=63.98, used_gib=0.0))
    r = gpu_gate.check(reader=lambda: cards, proc_scanner=lambda: [p],
                       port_checker=lambda port: True, n=3, interval=0,
                       sleep=lambda s: None)
    assert not r.ok
    assert r.residues == []
    assert [x.pid for x in r.suspects] == [91]
    assert any("cannot be proven" in f for f in r.failures)


def test_admission_uses_the_registry_for_residues(tmp_path):
    fake_proc(tmp_path, 800)
    reg = Registry(path=str(tmp_path / "r.json"), proc_root=str(tmp_path))
    reg.register(800, "w")
    assert reg.check(800).owned
    p = gpu_gate.GpuProc(pid=800, user="1000", vram_mib=100, cmd="python w.py",
                         belongs_to_task=True, starttime=1000)
    cards = [gpu_gate.CardState(index=i, name="BW",
                                arch="gfx936:sramecc+:xnack-", cu=80,
                                total_gib=63.98, free_gib=63.98, used_gib=0.0)
             for i in range(2)]
    r = gpu_gate.check(reader=lambda: cards, proc_scanner=lambda: [p],
                       port_checker=lambda port: True, n=3, interval=0,
                       sleep=lambda s: None)
    assert [x.pid for x in r.residues] == [800]


def test_probe_env_and_cleanup_agree_on_identity(tmp_path):
    """End to end: a supervised worker is found, classified and stopped."""
    reg = Registry(path=str(tmp_path / "r.json"))
    from ..proc_supervisor import SupervisedProcess
    sp = SupervisedProcess([sys.executable, WORKER, "--mode", "hang",
                            "--state", str(tmp_path / "s.json"), "--role", "w"],
                           role="w", workdir=str(tmp_path), registry=reg)
    sp.start()
    try:
        rec = reg.records[sp.proc.pid]
        assert rec.starttime == proc_identity.read(sp.proc.pid).starttime
        assert rec.cmd.endswith("--role w"), rec.cmd
        res = proc_guard.cleanup_owned(reg, grace=3.0)
        assert res["still_alive"] == []
        time.sleep(0.2)
        assert sp.proc.poll() is not None
    finally:
        sp.terminate_group(grace=2.0)
