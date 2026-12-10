import os
import sys
import time

import pytest

from q4runtime import proc
from q4runtime.proc import SelfKillRefused, Supervisor, find_orphans, group_members

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="/proc based"
)


def test_child_gets_its_own_session():
    sup = Supervisor()
    c = sup.spawn("sleeper", ["sleep", "30"])
    try:
        assert c.pgid != os.getpgid(0)
        assert c.pgid == c.pid
        assert c.pid in group_members(c.pgid)
    finally:
        sup.teardown_all(grace=1.0)


def test_teardown_kills_whole_group():
    sup = Supervisor()
    c = sup.spawn("sleeper", ["sleep", "30"])
    res = sup.teardown("sleeper", grace=3.0)
    assert res["pgid"] == c.pgid
    assert c.pgid in res["members_before"]
    assert res["members_after"] == []
    assert not proc.alive(c.pid)


def test_teardown_grandchild_too():
    sup = Supervisor()
    c = sup.spawn("tree", ["sh", "-c", "sleep 30 & sleep 30"])
    time.sleep(0.3)
    before = group_members(c.pgid)
    assert len(before) >= 2, before
    res = sup.teardown("tree", grace=3.0)
    assert res["members_after"] == []


def test_refuses_to_kill_own_group():
    sup = Supervisor()
    c = sup.spawn("sleeper", ["sleep", "10"])
    try:
        c.pgid = os.getpgid(0)
        with pytest.raises(SelfKillRefused):
            sup.teardown("sleeper")
    finally:
        c.pgid = c.pid
        sup.teardown("sleeper", grace=1.0)


def test_unknown_child_is_reported_not_raised():
    sup = Supervisor()
    assert sup.teardown("nope")["result"] == "unknown_child"


def test_orphan_definition_holds():
    """Whatever find_orphans reports must be a group member whose parent is
    outside the group. This is the invariant, independent of scheduling."""
    sup = Supervisor()
    c = sup.spawn("tree", ["sh", "-c", "sleep 30 & sleep 30"])
    try:
        time.sleep(0.4)
        members = group_members(c.pgid)
        for p in find_orphans(c.pgid):
            assert p in members
            assert p != os.getpid()
            pp = proc.ppid_of(p)
            assert pp is None or pp == 1 or proc.pgid_of(pp) != c.pgid
    finally:
        sup.teardown("tree", grace=2.0)


def test_real_orphan_is_detected():
    """Fork once, parent exits, grandchild keeps sleeping inside our session."""
    sup = Supervisor()
    code = (
        "import os, sys, time\n"
        "if os.fork() == 0:\n"
        "    time.sleep(30)\n"
        "    os._exit(0)\n"
        "time.sleep(0.2)\n"
        "os._exit(0)\n"
    )
    c = sup.spawn("forker", [sys.executable, "-c", code])
    try:
        deadline = time.time() + 6.0
        found = []
        while time.time() < deadline:
            found = [p for p in find_orphans(c.pgid) if proc.alive(p)]
            if found:
                break
            time.sleep(0.05)
        assert found, "live orphan not detected"
    finally:
        sup.teardown("forker", grace=2.0)


def test_second_teardown_is_idempotent():
    sup = Supervisor()
    sup.spawn("sleeper", ["sleep", "30"])
    first = sup.teardown("sleeper", grace=2.0)
    second = sup.teardown("sleeper", grace=1.0)
    assert first["members_after"] == []
    assert second["members_after"] == []
    assert second["signals"] == ["already_gone"]
