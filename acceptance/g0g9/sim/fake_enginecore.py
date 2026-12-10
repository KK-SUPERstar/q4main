"""A miniature engine that runs several fake workers and reports what broke.

This exists to prove one thing the real node could not: that a failure is
attributed to a named stage and a named worker, instead of collapsing into
"Engine core initialization failed".

Workers are waited on concurrently, so a hang in one does not hide a failure in
another. When any worker fails, the remaining ones are cancelled through their
own process groups, and the registry is then re-checked to prove nothing of this
run survived.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))

from acceptance.g0g9.crash_guard import CrashGuard  # noqa: E402
from acceptance.g0g9.proc_registry import Registry  # noqa: E402
from acceptance.g0g9.proc_supervisor import SupervisedProcess  # noqa: E402

SCENARIOS = {
    "normal": ["normal", "normal"],
    "one_fails": ["normal", "exception"],
    "cancel_all": ["hang", "exception"],
    "timeout": ["hang", "normal"],
    "sudden_exit": ["die_during", "normal"],
    "segv": ["sigsegv", "normal"],
}


def build(scenario, workdir, worker_py, registry, state_dir):
    modes = SCENARIOS[scenario]
    procs = []
    for i, mode in enumerate(modes):
        role = f"worker{i}"
        state = os.path.join(state_dir, f"{role}.state.json")
        timeout = 3.0 if (scenario == "timeout" and i == 0) else None
        sp = SupervisedProcess(
            [sys.executable, worker_py, "--mode", mode, "--state", state,
             "--role", role, "--tag", scenario],
            role=role, workdir=workdir, registry=registry,
            timeout=timeout, snapshot_path=state, log_prefix="worker")
        procs.append((role, state, sp))
    return procs


def worker_stage(state_path):
    data = CrashGuard(state_path).load()
    if not data:
        return None, None
    for e in reversed(data.get("stages", [])):
        if e.get("phase") == "fail":
            return e.get("name"), e.get("error")
    return data.get("current_stage"), data.get("failure")


def run_scenario(scenario, workdir, worker_py):
    os.makedirs(workdir, exist_ok=True)
    state_dir = os.path.join(workdir, "state")
    os.makedirs(state_dir, exist_ok=True)
    registry = Registry(path=os.path.join(workdir, "registry.json"))

    procs = build(scenario, workdir, worker_py, registry, state_dir)
    for _, _, sp in procs:
        sp.start()
    registry.save()

    infos, stages = {}, {}
    with ThreadPoolExecutor(max_workers=len(procs)) as pool:
        futures = {pool.submit(sp.wait): (role, state)
                   for role, state, sp in procs}
        for fut, (role, state) in futures.items():
            try:
                infos[role] = fut.result(timeout=30).as_dict()
            except Exception as e:  # noqa: BLE001
                infos[role] = {"role": role, "error": repr(e)}
            stages[role] = worker_stage(state)

    # Any failure cancels whatever is still running in this run's groups.
    failed = [r for r, i in infos.items()
              if i.get("exit_kind") in ("python_error", "nonzero", "signalled",
                                        "timeout", "unknown")]
    cancelled = []
    if failed:
        for role, _, sp in procs:
            if sp.proc and sp.proc.poll() is None:
                sp.terminate_group(grace=2.0)
                cancelled.append(role)

    left = registry.owned()
    leaked = [o.as_dict() for o in left]

    culprit = None
    for role in failed:
        stage, err = stages.get(role, (None, None))
        culprit = {"worker": role, "stage": stage, "error": err}
        break

    return {
        "scenario": scenario,
        "workers": infos,
        "worker_stages": {k: {"stage": v[0], "error": v[1]} for k, v in stages.items()},
        "failed_workers": failed,
        "cancelled": cancelled,
        "culprit": culprit,
        "leaked_after_cleanup": leaked,
        "verdict": describe(scenario, failed, culprit, cancelled, leaked),
    }


def describe(scenario, failed, culprit, cancelled, leaked):
    if not failed:
        return f"{scenario}: all workers exited normally"
    stage = culprit["stage"] if culprit else "unknown"
    worker = culprit["worker"] if culprit else "?"
    base = f"{scenario}: {worker} failed in {stage}"
    if culprit and culprit["error"]:
        base += f" ({culprit['error']})"
    if cancelled:
        base += f"; cancelled {','.join(cancelled)}"
    if leaked:
        base += f"; LEAKED {len(leaked)} process(es)"
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True, choices=sorted(SCENARIOS))
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--worker", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "fake_worker.py"))
    ap.add_argument("--out")
    a = ap.parse_args()

    t0 = time.time()
    report = run_scenario(a.scenario, a.workdir, a.worker)
    report["duration_s"] = round(time.time() - t0, 2)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
    print(text)
    return 0 if not report["leaked_after_cleanup"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
