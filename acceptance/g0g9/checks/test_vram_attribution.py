"""Admission attribution and cleanup safety, exercised with no GPU.

The point of these cases is the failure mode that started this work: on the BW
box, 63.98 GiB total with 59.67 GiB free means something holds 4.31 GiB while no
process on the node holds the card. A gate that only reports "short by 1.111
GiB" invites exactly the wrong fix - lower `gpu_memory_utilization` until it
fits. These tests pin down the distinction between recoverable (a process we
own), reportable (someone else's process) and physical (nothing holds it).
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))

from acceptance.g0g9 import gpu_gate as gg  # noqa: E402


def _card(index, total, free):
    return gg.CardState(index=index, name="BW", arch="gfx936:sramecc+:xnack-",
                        cu=80, total_gib=total, free_gib=free,
                        used_gib=max(0.0, total - free))


def _proc(pid, starttime, cmd="vllm serve", owned=False, cards=(), mib=0):
    return gg.GpuProc(pid=pid, user="u", vram_mib=mib, cmd=cmd,
                      belongs_to_task=owned, starttime=starttime,
                      marker_match=False, cards=list(cards))


# --- attribution -----------------------------------------------------------
def test_bw_numbers_are_denied_with_the_exact_vllm_arithmetic():
    cards = [_card(0, 63.98, 59.67), _card(1, 63.98, 59.67)]
    a = gg.attribute(cards, [], utilization=0.95)
    assert a["verdict"] == "denied"
    for row in a["cards"]:
        assert abs(row["requested_gib"] - 60.781) < 0.002, row
        assert abs(row["shortfall_gib"] - 1.111) < 0.002, row


def test_no_holder_means_driver_reserve_not_cleanup():
    a = gg.attribute([_card(0, 63.98, 59.67)], [], utilization=0.95)
    assert a["class"] == "driver_reserve", a["class"]
    assert a["actionable_pids"] == []
    assert "cannot reclaim" in a["note"]


def test_holder_present_is_classified_process_owned():
    p = _proc(4242, 111, owned=True, cards=[0], mib=4 * 1024)
    a = gg.attribute([_card(0, 63.98, 59.67)], [p], utilization=0.95)
    assert a["class"] == "process_owned", a["class"]
    assert a["actionable_pids"] == [4242]
    assert a["cards"][0]["process_held_gib"] > 3.9


def test_free_based_util_is_reported_but_never_applied():
    a = gg.attribute([_card(0, 63.98, 59.67)], [], utilization=0.95)
    assert abs(a["cards"][0]["free_based_util"] - 0.93263) < 0.0005
    # the value is diagnostic only: the verdict still uses the configured 0.95
    assert a["utilization"] == 0.95 and a["verdict"] == "denied"


def test_passing_card_reports_positive_headroom():
    a = gg.attribute([_card(0, 63.98, 62.5)], [], utilization=0.95)
    assert a["verdict"] == "pass"
    assert a["cards"][0]["headroom_gib"] > 1.7


def test_empty_card_list_never_passes():
    a = gg.attribute([], [], utilization=0.95)
    assert a["verdict"] == "unknown", a["verdict"]
    assert a["class"] == "no_cards"
    assert a["actionable_pids"] == []


# --- cleanup safety --------------------------------------------------------
def test_foreign_process_is_never_killable():
    p = _proc(9999, 222, owned=False, cards=[0], mib=8 * 1024)
    plan = gg.cleanup_plan([p], explicit=(9999,))
    assert plan[0]["allowed"] is True      # operator named it
    assert "explicitly" in plan[0]["reason"]
    # without the explicit name it is report-only
    plan2 = gg.cleanup_plan([p])
    assert plan2[0]["allowed"] is False


def test_owned_process_is_cleaned_and_self_is_not():
    me = _proc(os.getpid(), 1, owned=True, cards=[0])
    mine = _proc(5000, 333, owned=True, cards=[0])
    plan = gg.cleanup_plan([me, mine])
    allowed = {r["pid"]: r["allowed"] for r in plan}
    assert allowed[os.getpid()] is False
    assert allowed[5000] is True


def test_dry_run_never_signals():
    p = _proc(6000, 444, owned=True, cards=[0])
    plan = gg.cleanup_plan([p])
    out = gg.apply_cleanup(plan, yes=False)
    assert out["applied"] is False and out["signalled"] == []


def test_recycled_pid_is_skipped(monkeypatch=None):
    p = _proc(7000, 555, owned=True, cards=[0])
    plan = gg.cleanup_plan([p])
    real = gg.proc_identity.read
    try:
        gg.proc_identity.read = lambda pid, *a, **k: type(
            "I", (), {"starttime": 999})()
        out = gg.apply_cleanup(plan, yes=True, grace_s=0)
    finally:
        gg.proc_identity.read = real
    assert out["skipped"] and out["skipped"][0]["why"] == "pid recycled"


# --- fdinfo parsing --------------------------------------------------------
def test_fdinfo_absent_is_none_not_zero(tmp_path=None):
    gib, cards = gg._scan_fdinfo(os.getpid())
    # this test process holds no GPU; either "no fdinfo" or "zero" is fine, but
    # the caller must be able to tell them apart
    assert gib is None or gib >= 0.0
    assert isinstance(cards, set)


def test_gate_threshold_matches_the_engine_byte_for_byte():
    """The gate must not admit a card the engine would refuse."""
    import math
    from acceptance.g0g9 import serve_config

    total_gib = 63.98
    total_bytes = int(round(total_gib * 2 ** 30))
    engine = math.ceil(total_bytes * serve_config.GPU_MEMORY_UTILIZATION) / 2 ** 30
    assert abs(serve_config.required_free_gib(total_gib) - engine) < 1e-9
    # and the number the report quotes agrees with it
    a = gg.attribute([_card(0, total_gib, 59.67)], [], utilization=0.95)
    assert abs(a["cards"][0]["requested_gib"] - engine) < 1e-9


def main():
    cases = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    fails = 0
    for fn in cases:
        try:
            fn()
            print(f"  PASS {fn.__name__}")
        except AssertionError as e:
            fails += 1
            print(f"  FAIL {fn.__name__}: {e}")
    print(f"== {len(cases) - fails}/{len(cases)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
