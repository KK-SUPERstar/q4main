#!/usr/bin/env python3
"""C02 fault-injection harness (CPU, no device, no weights).

Drives the product supervisor (acceptance.g0g9.proc_supervisor) through every
controlled failure mode of fake_worker, checks the deepest failure point is
located, and audits for orphaned children. Writes injection_summary.json.

This is a new acceptance harness under acceptance/checks_c01; it does not
modify any existing test.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = "/public/home/ac9nhstknb/q4main"
sys.path.insert(0, REPO)

from acceptance.g0g9.proc_supervisor import run_supervised, SupervisedProcess  # noqa: E402

WORKER = str(Path(REPO) / "acceptance/g0g9/fakes/fake_worker.py")
PY = sys.executable

# mode -> (expected exit_kind, expected signal_no or None, expected rc or None)
EXPECT = {
    "normal": ("exited", None, 0),
    "exception": ("python_error", None, None),
    "nonzero": ("nonzero", None, 3),
    "sigterm": ("signalled", 15, None),
    "sigkill": ("signalled", 9, None),
    "sigsegv": ("signalled", 11, None),
    "hang": ("timeout", None, None),
    "die_during": ("nonzero", None, 7),
}


def alive_worker_pids():
    pids = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            cmd = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if "fake_worker.py" in cmd:
            pids.append(int(p.name))
    return pids


def run_mode(mode, timeout=10.0):
    d = tempfile.mkdtemp(prefix="c01-inj-")
    snap = os.path.join(d, "s.json")
    t0 = time.monotonic()
    info = run_supervised(
        [PY, WORKER, "--mode", mode, "--state", snap, "--dwell", "0.02"],
        "w", d, timeout=timeout, snapshot_path=snap,
    )
    el = time.monotonic() - t0
    exp_kind, exp_sig, exp_rc = EXPECT[mode]
    checks = {
        "kind_ok": info.exit_kind == exp_kind,
        "signal_ok": (exp_sig is None or info.signal_no == exp_sig),
        "rc_ok": (exp_rc is None or info.returncode == exp_rc),
    }
    snap_data = {}
    try:
        snap_data = json.loads(Path(snap).read_text())
    except (OSError, ValueError):
        pass
    return {
        "mode": mode,
        "elapsed_s": round(el, 3),
        "exit_kind": info.exit_kind,
        "terminated_by": info.terminated_by,
        "timed_out": info.timed_out,
        "returncode": info.returncode,
        "signal_no": info.signal_no,
        "duration_s": info.duration_s,
        "snapshot_stage": snap_data.get("current_stage"),
        "snapshot_failure": snap_data.get("failure"),
        "checks": checks,
        "classification_ok": all(checks.values()),
        "stdout_path": info.stdout_path,
        "stderr_tail": info.stderr_tail[-300:],
    }


def concurrent_injection(n=6):
    d = tempfile.mkdtemp(prefix="c01-conc-")
    modes = ["sigsegv", "sigkill", "exception", "sigterm", "die_during", "hang"]
    procs = []
    t0 = time.monotonic()
    for i in range(n):
        mode = modes[i % len(modes)]
        snap = os.path.join(d, f"{i}.json")
        sp = SupervisedProcess(
            [PY, WORKER, "--mode", mode, "--state", snap, "--dwell", "0.02"],
            role="w", workdir=d, timeout=3.0, snapshot_path=snap,
        )
        sp.start()
        procs.append((mode, sp, snap))
    results = []
    for mode, sp, snap in procs:
        info = sp.wait()
        snap_data = {}
        try:
            snap_data = json.loads(Path(snap).read_text())
        except (OSError, ValueError):
            pass
        results.append({
            "mode": mode,
            "exit_kind": info.exit_kind,
            "signal_no": info.signal_no,
            "returncode": info.returncode,
            "snapshot_stage": snap_data.get("current_stage"),
        })
    el = time.monotonic() - t0
    time.sleep(0.5)
    orphans = alive_worker_pids()
    return {
        "spawned": n,
        "elapsed_s": round(el, 3),
        "results": results,
        "orphan_pids": orphans,
        "orphan_count": len(orphans),
    }


def main():
    out_dir = Path(REPO) / "acceptance/checks_c01"
    out_dir.mkdir(parents=True, exist_ok=True)

    before = alive_worker_pids()
    sequential = [run_mode(m) for m in EXPECT]
    conc = concurrent_injection()
    after = alive_worker_pids()

    summary = {
        "sequential": sequential,
        "sequential_all_ok": all(r["classification_ok"] for r in sequential),
        "concurrent": conc,
        "orphans_before": before,
        "orphans_after": after,
        "orphan_count": len(after),
    }
    (out_dir / "injection_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps({
        "sequential_all_ok": summary["sequential_all_ok"],
        "concurrent_orphans": conc["orphan_count"],
        "orphan_count": len(after),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
