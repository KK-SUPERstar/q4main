"""The escalation must not turn a child's fault into our own kill.

The defect these cases pin down: under contention a child that faults starts
dumping core, which takes seconds. The supervisor's grace expired first, it sent
SIGKILL, and the record said "killed by signal 9" for a process that had died of
SIGSEGV - so a real crash looked like a supervisor problem and vice versa.

Both cases run real children; nothing is mocked, because the thing under test is
how the kernel reports an exit.
"""
from __future__ import annotations

import os
import signal
import sys
import textwrap
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))

from acceptance.g0g9 import proc_supervisor as ps  # noqa: E402

BUSY_THEN_SEGV = textwrap.dedent('''
    import os, signal, time
    # Simulate a core dump in progress: ignore the polite request, keep the CPU
    # busy past the supervisor's grace, then die of the signal that matters.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    end = time.monotonic() + float(os.environ["BURN_S"])
    while time.monotonic() < end:
        sum(i * i for i in range(20000))
    os.kill(os.getpid(), signal.SIGSEGV)
''')

HUNG = textwrap.dedent('''
    import signal, time
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    time.sleep(600)
''')


def _run(tmpdir, code, timeout, burn=None):
    script = os.path.join(str(tmpdir), "child.py")
    with open(script, "w") as f:
        f.write(code)
    env = dict(os.environ)
    if burn is not None:
        env["BURN_S"] = str(burn)
    sup = ps.SupervisedProcess([sys.executable, script], role="test",
                        workdir=str(tmpdir), env=env, timeout=timeout,
                        log_prefix="t")
    sup.start()
    return sup.wait()


def test_busy_child_fault_survives_the_grace(tmp_path):
    """The regression: burn past the grace, then SEGV - the cause must be 11."""
    t0 = time.monotonic()
    info = _run(tmp_path, BUSY_THEN_SEGV, timeout=0.3, burn=ps.TIMEOUT_GRACE_S + 0.7)
    elapsed = time.monotonic() - t0
    if os.environ.get("DBG"):
        print("DBG", {k: v for k, v in info.as_dict().items()
                      if k in ("signal_no","returncode","exit_kind","terminated_by",
                               "escalated","escalation_reason","state_before_kill","cpu_delta_s")},
              "elapsed", round(elapsed, 2))
    assert info.signal_no == signal.SIGSEGV, (info.signal_no, info.escalation_reason)
    assert info.escalated is False, info.escalation_reason
    assert info.killed_by_supervisor is False, info.escalation_reason
    # it really did outlive the first grace window, otherwise the case proves
    # nothing
    assert elapsed > ps.TIMEOUT_GRACE_S, round(elapsed, 2)


FAST_SEGV = textwrap.dedent('''
    import os, signal, time
    # Ignores the polite request and dies of its own fault inside the grace
    # window: the record must still name signal 11, not our SIGTERM.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    # long enough that SIGTERM always lands after the handler is installed,
    # short enough to stay inside the polite grace window
    time.sleep(0.6)
    os.kill(os.getpid(), signal.SIGSEGV)
''')


def test_fault_inside_grace_is_still_the_childs(tmp_path):
    """Found by the 100-round injection: signal 11 was labelled as our SIGTERM."""
    info = _run(tmp_path, FAST_SEGV, timeout=0.25)
    assert info.signal_no == signal.SIGSEGV, (info.signal_no, info.escalation_reason)
    assert info.escalated is False, info.escalation_reason
    assert info.killed_by_supervisor is False, info.terminated_by
    assert info.terminated_by.startswith("child"), info.terminated_by

def test_hung_child_is_escalated_and_labelled(tmp_path):
    info = _run(tmp_path, HUNG, timeout=0.3)
    assert info.escalated is True
    assert "hung" in info.escalation_reason, info.escalation_reason
    assert info.killed_by_supervisor is True
    assert info.signal_no == signal.SIGKILL


def test_clean_exit_is_untouched(tmp_path):
    info = _run(tmp_path, "print('ok')", timeout=30)
    assert info.returncode == 0 and info.escalated is False
    assert info.exit_kind == "exited"


def main():
    cases = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    fails = 0
    import inspect
    arg = globals().get("tmp_path")
    for fn in cases:
        try:
            fn(arg) if len(inspect.signature(fn).parameters) else fn()
            print(f"  PASS {fn.__name__}")
        except AssertionError as e:
            fails += 1
            print(f"  FAIL {fn.__name__}: {e}")
    print(f"== {len(cases) - fails}/{len(cases)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    import pathlib
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        class P:  # minimal tmp_path stand-in for direct execution
            def __init__(self, p): self.p = pathlib.Path(p)
            def __fspath__(self): return str(self.p)
            def __str__(self): return str(self.p)
        globals()["tmp_path"] = P(d)
        sys.exit(main())
