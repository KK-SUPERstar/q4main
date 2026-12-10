import time

import pytest

from q4runtime.state import ALLOWED, IllegalTransition, Phase, StateMachine

HAPPY = [
    Phase.ENV_CHECK, Phase.HW_CHECK, Phase.STARTING, Phase.WORKER_INIT,
    Phase.READY, Phase.SERVING, Phase.STOPPING, Phase.STOPPED,
]


def test_happy_path_reaches_stopped():
    sm = StateMachine()
    for p in HAPPY:
        sm.transition(p)
    assert sm.phase is Phase.STOPPED
    assert len(sm.history) == len(HAPPY)
    assert sm.trail().startswith("init ->")


def test_cannot_skip_phases():
    sm = StateMachine()
    for target in (Phase.READY, Phase.SERVING, Phase.STARTING):
        with pytest.raises(IllegalTransition):
            sm.transition(target)


def test_failed_is_terminal_except_cleanup():
    sm = StateMachine()
    sm.fail("worker died")
    assert sm.phase is Phase.FAILED
    with pytest.raises(IllegalTransition):
        sm.transition(Phase.SERVING)
    sm.transition(Phase.STOPPING, "cleanup after failure")
    assert sm.phase is Phase.STOPPING


def test_stopped_accepts_nothing():
    sm = StateMachine()
    for p in HAPPY:
        sm.transition(p)
    for target in Phase:
        if target is Phase.STOPPED:
            continue
        with pytest.raises(IllegalTransition):
            sm.transition(target)


def test_deadline_expires():
    sm = StateMachine(timeouts={Phase.ENV_CHECK: 0.05})
    sm.transition(Phase.ENV_CHECK)
    assert not sm.expired()
    time.sleep(0.12)
    assert sm.expired()
    assert sm.deadline_left() < 0


def test_phase_without_budget_never_expires():
    sm = StateMachine(timeouts={})
    sm.transition(Phase.ENV_CHECK)
    time.sleep(0.02)
    assert sm.budget() is None
    assert not sm.expired()


def test_listener_observes_every_edge():
    seen = []
    sm = StateMachine()
    sm.on_transition(seen.append)
    for p in HAPPY[:3]:
        sm.transition(p)
    assert [t.to for t in seen] == HAPPY[:3]
    assert seen[0].frm is Phase.INIT


def test_every_phase_reachable():
    inbound = set()
    for tos in ALLOWED.values():
        inbound |= tos
    unreachable = set(Phase) - inbound - {Phase.INIT}
    assert not unreachable, f"unreachable phases: {unreachable}"
