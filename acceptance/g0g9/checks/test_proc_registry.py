"""Registry is the proof of ownership; these tests pin that down."""
from __future__ import annotations

import json
import os

import pytest

from .. import proc_registry
from ..proc_registry import ProcRecord, Registry


def fake_stat(ppid=1, pgid=100, sid=100, starttime=5000):
    return (ppid, pgid, sid, starttime)


def test_register_then_owned(monkeypatch):
    monkeypatch.setattr(proc_registry, "_read_stat", lambda pid, root="/proc": fake_stat())
    monkeypatch.setattr(proc_registry, "_cmdline", lambda pid, root="/proc": "python x")
    monkeypatch.setattr(proc_registry, "_uid", lambda pid, root="/proc": 1000)
    reg = Registry()
    rec = reg.register(1234, "worker0")
    assert rec.pid == 1234 and rec.pgid == 100
    own = reg.check(1234)
    assert own.owned and own.starttime_matches


def test_pid_reuse_is_detected(monkeypatch):
    monkeypatch.setattr(proc_registry, "_read_stat", lambda pid, root="/proc": fake_stat())
    monkeypatch.setattr(proc_registry, "_cmdline", lambda pid, root="/proc": "")
    monkeypatch.setattr(proc_registry, "_uid", lambda pid, root="/proc": 1000)
    reg = Registry()
    reg.register(1234, "worker0")

    # Same pid, different start time: the kernel recycled it.
    monkeypatch.setattr(proc_registry, "_read_stat",
                        lambda pid, root="/proc": fake_stat(starttime=9999))
    own = reg.check(1234)
    assert own.alive and not own.starttime_matches and not own.owned
    assert "pid reused" in own.reason


def test_gone_process_not_owned(monkeypatch):
    monkeypatch.setattr(proc_registry, "_read_stat", lambda pid, root="/proc": fake_stat())
    monkeypatch.setattr(proc_registry, "_cmdline", lambda pid, root="/proc": "")
    monkeypatch.setattr(proc_registry, "_uid", lambda pid, root="/proc": 1000)
    reg = Registry()
    reg.register(1234, "worker0")
    monkeypatch.setattr(proc_registry, "_read_stat", lambda pid, root="/proc": None)
    own = reg.check(1234)
    assert not own.owned and own.reason == "gone"


def test_owned_filters_reused_and_dead(monkeypatch):
    state = {101: fake_stat(pgid=101), 102: fake_stat(pgid=102)}
    monkeypatch.setattr(proc_registry, "_read_stat",
                        lambda pid, root="/proc": state.get(pid))
    monkeypatch.setattr(proc_registry, "_cmdline", lambda pid, root="/proc": "")
    monkeypatch.setattr(proc_registry, "_uid", lambda pid, root="/proc": 1000)
    reg = Registry()
    reg.register(101, "a")
    reg.register(102, "b")
    state[102] = fake_stat(pgid=102, starttime=1)
    assert [o.record.pid for o in reg.owned()] == [101]


def test_prune_drops_invalid(monkeypatch):
    monkeypatch.setattr(proc_registry, "_read_stat", lambda pid, root="/proc": fake_stat())
    monkeypatch.setattr(proc_registry, "_cmdline", lambda pid, root="/proc": "")
    monkeypatch.setattr(proc_registry, "_uid", lambda pid, root="/proc": 1000)
    reg = Registry()
    reg.register(201, "a")
    monkeypatch.setattr(proc_registry, "_read_stat", lambda pid, root="/proc": None)
    dropped = reg.prune()
    assert dropped[0]["pid"] == 201 and not reg.records


def test_save_load_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(proc_registry, "_read_stat", lambda pid, root="/proc": fake_stat())
    monkeypatch.setattr(proc_registry, "_cmdline", lambda pid, root="/proc": "run")
    monkeypatch.setattr(proc_registry, "_uid", lambda pid, root="/proc": 1000)
    reg = Registry(path=str(tmp_path / "reg.json"))
    reg.register(301, "enginecore")
    reg.save()

    raw = json.loads((tmp_path / "reg.json").read_text())
    assert raw["records"][0]["role"] == "enginecore"

    back = Registry.load(str(tmp_path / "reg.json"))
    assert back.records[301].starttime == 5000
    assert back.records[301].cmd == "run"


def test_save_leaves_no_temp_files(tmp_path, monkeypatch):
    monkeypatch.setattr(proc_registry, "_read_stat", lambda pid, root="/proc": fake_stat())
    monkeypatch.setattr(proc_registry, "_cmdline", lambda pid, root="/proc": "")
    monkeypatch.setattr(proc_registry, "_uid", lambda pid, root="/proc": 1000)
    reg = Registry(path=str(tmp_path / "reg.json"))
    reg.register(401, "w")
    reg.save()
    names = sorted(os.listdir(tmp_path))
    assert names == ["reg.json"]


def test_load_missing_file_is_empty(tmp_path):
    reg = Registry.load(str(tmp_path / "nope.json"))
    assert reg.records == {}


def test_load_corrupt_file_is_empty(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not json")
    assert Registry.load(str(p)).records == {}


def test_ancestors_contains_self():
    from .. import proc_guard
    chain = proc_guard.ancestors()
    assert os.getpid() in chain
