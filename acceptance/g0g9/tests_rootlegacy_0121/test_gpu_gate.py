"""Admission gate tests: no GPU, no container, no sleep."""
from __future__ import annotations

import pytest

from .. import gpu_gate, serve_config

TOTAL = 63.98


def card(i=0, arch="gfx936:sramecc+:xnack-", free=None, total=TOTAL):
    return gpu_gate.CardState(
        index=i, name="BW", arch=arch, cu=80, total_gib=total,
        free_gib=total if free is None else free,
        used_gib=0.0 if free is None else total - free)


def run(cards, procs=(), port_free=True, port=8001, n=3):
    calls = {"n": 0}

    def reader():
        calls["n"] += 1
        return [card(c.index, c.arch, c.free_gib, c.total_gib) for c in cards]

    return gpu_gate.check(port=port, reader=reader,
                          proc_scanner=lambda: list(procs),
                          port_checker=lambda p: port_free,
                          n=n, interval=0, sleep=lambda s: None)


def test_clean_pair_passes():
    r = run([card(0), card(1)])
    assert r.ok, r.failures
    assert r.stable and r.samples == 3
    assert r.shortages == []


def test_requirement_is_never_lowered():
    r = run([card(0, arch="gfx936:sramecc+:xnack-", free=59.67), card(1)])
    need = serve_config.required_free_gib(TOTAL)
    assert need == pytest.approx(0.95 * TOTAL, abs=1e-6)
    assert not r.ok
    assert r.shortages and r.shortages[0]["shortfall_gib"] == pytest.approx(
        need - 59.67, abs=0.01)


def test_single_card_rejected():
    r = run([card(0)])
    assert not r.ok
    assert any("expected 2 GPUs" in f for f in r.failures)


def test_wrong_arch_rejected():
    r = run([card(0), card(1, arch="gfx928")])
    assert not r.ok
    assert any("gfx936" in f for f in r.failures)


def test_shortfall_reported_per_device():
    r = run([card(0, free=55.0), card(1, free=63.0)])
    assert not r.ok
    devices = {s["device"] for s in r.shortages}
    assert devices == {0}
    s = r.shortages[0]
    assert s["shortfall_gib"] == pytest.approx(
        serve_config.required_free_gib(TOTAL) - 55.0, abs=0.01)


def test_residual_process_blocks_startup():
    p = gpu_gate.GpuProc(pid=4242, user="1000", vram_mib=4300,
                         cmd="python model_probe.py --model x",
                         belongs_to_task=True)
    r = run([card(0), card(1)], procs=[p])
    assert not r.ok
    assert [x.pid for x in r.residues] == [4242]
    assert any("residual" in f for f in r.failures)


def test_foreign_process_is_not_a_residue():
    p = gpu_gate.GpuProc(pid=99, user="2000", vram_mib=8000,
                         cmd="python train.py", belongs_to_task=False)
    r = run([card(0, free=55.0), card(1)], procs=[p])
    assert r.residues == []
    assert any("short by" in f for f in r.failures)


def test_port_conflict_rejected():
    r = run([card(0), card(1)], port_free=False)
    assert not r.ok
    assert any("8001" in f for f in r.failures)


def test_unstable_vram_rejected():
    seq = iter([60.5, 40.0, 60.5])
    r = gpu_gate.check(
        reader=lambda: [card(0, free=next(seq)), card(1)],
        proc_scanner=lambda: [], port_checker=lambda p: True,
        n=3, interval=0, sleep=lambda s: None)
    assert not r.ok
    assert any("did not settle" in f for f in r.failures)


def test_stable_within_tolerance():
    seq = iter([61.0, 61.1, 61.2])
    r = gpu_gate.check(
        reader=lambda: [card(0, free=next(seq)), card(1)],
        proc_scanner=lambda: [], port_checker=lambda p: True,
        n=3, interval=0, sleep=lambda s: None)
    assert r.stable and r.ok


def test_serialization_is_json_safe():
    import json
    r = run([card(0), card(1)])
    json.dumps(r.as_dict())


def test_scan_ignores_self(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu_gate, "_holds_gpu", lambda pid: True)
    monkeypatch.setattr(gpu_gate, "_read_proc_cmd",
                        lambda pid: "acceptance/g0g9 run")
    monkeypatch.setattr(gpu_gate, "_read_proc_user", lambda pid: "0")
    import os
    entry = str(os.getpid())
    (tmp_path / entry).mkdir()
    procs = gpu_gate.scan_gpu_procs(proc_root=str(tmp_path))
    assert all(p.pid != os.getpid() for p in procs)
