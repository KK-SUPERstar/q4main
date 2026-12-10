"""A child that fails in a controlled, reproducible way.

Each mode exercises one exit path the supervisor must classify correctly. The
process records its stages through CrashGuard, so a mode that cannot run Python
cleanup (SIGKILL, SIGSEGV) still leaves the last completed stage on disk.

Modes:
  normal        complete every stage and exit 0
  exception     raise an uncaught RuntimeError inside PROFILE_RUN
  nonzero       exit with code 3
  sigterm       raise SIGTERM against itself
  sigkill       write a snapshot, then SIGKILL itself
  sigsegv       write a snapshot, then die of SIGSEGV
  hang          stay alive until killed
  die_during    os._exit(7) in the middle of MODEL_LOAD
  spawn_fail    handled by the supervisor, not here
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))

from acceptance.g0g9.crash_guard import CrashGuard  # noqa: E402


def stage(guard, name, dwell):
    t = guard.enter(name)
    time.sleep(dwell)
    guard.exit(name, started_at=t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--role", default="worker")
    ap.add_argument("--dwell", type=float, default=0.05)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    guard = CrashGuard(a.state, extra={"role": a.role, "mode": a.mode, "tag": a.tag})
    guard.install()
    guard.note("argv", sys.argv[1:])
    print(f"[{a.role}] start mode={a.mode}", flush=True)

    stage(guard, "WORKER_INIT", a.dwell)

    if a.mode == "normal":
        stage(guard, "MODEL_LOAD", a.dwell)
        stage(guard, "PROFILE_RUN", a.dwell)
        print(f"[{a.role}] done", flush=True)
        return 0

    if a.mode == "exception":
        t = guard.enter("MODEL_LOAD")
        time.sleep(a.dwell)
        guard.exit("MODEL_LOAD", started_at=t)
        t = guard.enter("PROFILE_RUN")
        try:
            raise RuntimeError("simulated profile_run failure: out of memory")
        except RuntimeError as e:
            guard.fail("PROFILE_RUN", e, started_at=t)
            print(f"[{a.role}] raising", flush=True)
            raise

    if a.mode == "nonzero":
        stage(guard, "MODEL_LOAD", a.dwell)
        print(f"[{a.role}] exiting 3", flush=True)
        return 3

    if a.mode == "sigterm":
        stage(guard, "MODEL_LOAD", a.dwell)
        guard.enter("PROFILE_RUN")
        print(f"[{a.role}] raising SIGTERM", flush=True)
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(5)

    if a.mode == "sigkill":
        stage(guard, "MODEL_LOAD", a.dwell)
        guard.enter("PROFILE_RUN")
        print(f"[{a.role}] raising SIGKILL", flush=True)
        os.kill(os.getpid(), signal.SIGKILL)
        time.sleep(5)

    if a.mode == "sigsegv":
        stage(guard, "MODEL_LOAD", a.dwell)
        guard.enter("PROFILE_RUN")
        print(f"[{a.role}] raising SIGSEGV", flush=True)
        os.kill(os.getpid(), signal.SIGSEGV)
        time.sleep(5)

    if a.mode == "hang":
        stage(guard, "MODEL_LOAD", a.dwell)
        guard.enter("PROFILE_RUN")
        print(f"[{a.role}] hanging in PROFILE_RUN", flush=True)
        while True:
            time.sleep(0.5)

    if a.mode == "die_during":
        t = guard.enter("MODEL_LOAD")
        time.sleep(a.dwell)
        guard.note("about_to_die", True)
        print(f"[{a.role}] os._exit(7) mid-load", flush=True)
        sys.stdout.flush()
        os._exit(7)

    print(f"[{a.role}] unknown mode {a.mode}", file=sys.stderr, flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
