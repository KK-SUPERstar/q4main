"""Concurrent fault injection for the supervisor: N rounds, three child kinds.

Each round runs, in parallel with the others:

  crash  - ignores SIGTERM, then dies of SIGSEGV. The record must say signal 11
           and must not claim the supervisor killed it.
  hung   - ignores SIGTERM and never finishes. Must be escalated, and the record
           must say the kill was ours.
  clean  - exits 0 immediately. Must never be escalated.

The point of running them together, repeatedly, is that the failure this guards
against only appears under contention: the supervisor's grace window and the
child's own death race, and whichever lands first decides what the report says.

Children set RLIMIT_CORE=0 so a hundred deliberate crashes do not fill the
filesystem; the "busy while dying" variant is covered separately by
test_supervisor_escalation.py, which burns CPU instead of dumping core.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))

from acceptance.g0g9 import proc_supervisor as ps  # noqa: E402

CRASH = """
import os, resource, signal, time
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
signal.signal(signal.SIGTERM, signal.SIG_IGN)
time.sleep(0.05)
os.kill(os.getpid(), signal.SIGSEGV)
"""

HUNG = """
import signal, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
time.sleep(600)
"""

CLEAN = "print('ok')\n"


def _round(tmpdir, idx, timeout):
    """One round: three children at once. Returns a list of (kind, verdict)."""
    out = []

    def one(kind, code, expect):
        d = os.path.join(tmpdir, f"r{idx}-{kind}")
        os.makedirs(d, exist_ok=True)
        script = os.path.join(d, "child.py")
        with open(script, "w") as f:
            f.write(code)
        sup = ps.SupervisedProcess([sys.executable, script], role=kind, workdir=d,
                            timeout=timeout, log_prefix=f"r{idx}")
        try:
            sup.start()
            info = sup.wait()
        except Exception as e:  # a supervisor bug must be reported, not hidden
            out.append((kind, {"pass": False, "why": f"{type(e).__name__}: {e}"}))
            return
        verdict = expect(info)
        out.append((kind, verdict))

    def crash_expect(info):
        ok = (info.signal_no == 11 and not info.escalated
              and not info.killed_by_supervisor)
        return {"pass": bool(ok), "signal": info.signal_no,
                "escalated": info.escalated,
                "why": "" if ok else f"signal={info.signal_no} "
                                     f"escalated={info.escalated} "
                                     f"reason={info.escalation_reason}"}

    def hung_expect(info):
        ok = info.escalated and info.signal_no == 9
        return {"pass": bool(ok), "signal": info.signal_no,
                "escalated": info.escalated,
                "why": "" if ok else f"escalated={info.escalated} "
                                     f"signal={info.signal_no}"}

    def clean_expect(info):
        ok = info.returncode == 0 and not info.escalated
        return {"pass": bool(ok), "rc": info.returncode,
                "escalated": info.escalated,
                "why": "" if ok else f"rc={info.returncode}"}

    ts = [threading.Thread(target=one, args=("crash", CRASH, crash_expect)),
          threading.Thread(target=one, args=("hung", HUNG, hung_expect)),
          threading.Thread(target=one, args=("clean", CLEAN, clean_expect))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return out


def _load(n):
    """Background CPU load, so the rounds really do contend."""
    stop = threading.Event()

    def spin():
        while not stop.is_set():
            sum(i * i for i in range(20000))

    ts = [threading.Thread(target=spin, daemon=True) for _ in range(n)]
    for t in ts:
        t.start()
    return stop


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=0.2)
    ap.add_argument("--load", type=int, default=2)
    ap.add_argument("--out")
    a = ap.parse_args()

    stop = _load(a.load) if a.load else None
    results, failures = [], []
    pending = []
    lock = threading.Lock()
    sem = threading.Semaphore(a.concurrency)
    done = threading.Event()
    remaining = [a.rounds]

    def worker(idx):
        with sem:
            try:
                r = _round(TMP, idx, a.timeout)
            except Exception as e:
                r = [("round", {"pass": False, "why": f"{type(e).__name__}: {e}"})]
            with lock:
                results.append((idx, r))
                for kind, v in r:
                    if not v["pass"]:
                        failures.append({"round": idx, "kind": kind, **v})
                remaining[0] -= 1
                if remaining[0] <= 0:
                    done.set()

    t0 = time.monotonic()
    for i in range(a.rounds):
        threading.Thread(target=worker, args=(i,), daemon=True).start()
    done.wait(timeout=max(120.0, a.rounds * 4.0))
    if stop:
        stop.set()
    elapsed = round(time.monotonic() - t0, 1)

    summary = {
        "rounds": a.rounds,
        "concurrency": a.concurrency,
        "timeout_s": a.timeout,
        "background_load": a.load,
        "elapsed_s": elapsed,
        "completed_rounds": len(results),
        "checks": sum(len(r) for _, r in results),
        "failures": len(failures),
        "failure_detail": failures[:20],
        "verdict": "PASS" if not failures and len(results) == a.rounds else "FAIL",
    }
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
    print(text)
    return 0 if summary["verdict"] == "PASS" else 1


TMP = tempfile.mkdtemp(prefix="q4-inject-")

if __name__ == "__main__":
    raise SystemExit(main())
