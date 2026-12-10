"""A miniature engine that runs several fake workers and reports what broke.

The point is to prove one thing the real node could not: a failure is
attributed to a named stage and a named worker, instead of collapsing into
"Engine core initialization failed".

Two rules keep the drill honest:
  * every worker has a hard timeout, so a hung fake can never outlive the
    scenario and leave an orphan behind
  * the first failure cancels the rest at once, the way a real engine does,
    and the cancellation is recorded separately from the original fault
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))

from acceptance.g0g9.crash_guard import CrashGuard  # noqa: E402
from acceptance.g0g9.proc_registry import Registry  # noqa: E402
from acceptance.g0g9.proc_supervisor import SupervisedProcess  # noqa: E402

HARD_TIMEOUT = 8.0
SCENARIO_DEADLINE = 40.0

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
        timeout = 2.0 if (scenario == "timeout" and i == 0) else HARD_TIMEOUT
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

    infos, stages, cancelled = {}, {}, []
    cancel_set = set()
    pending = {sp: (role, state) for role, state, sp in procs}
    deadline = time.time() + SCENARIO_DEADLINE

    def collect(sp):
        role, state = pending.pop(sp)
        infos[role] = sp.wait().as_dict()
        stages[role] = worker_stage(state)
        return infos[role]

    while pending and time.time() < deadline:
        stop_rest = False
        for sp in list(pending):
            if sp.proc.poll() is None:
                sp.ensure_timeout()
            if sp.proc.poll() is None:
                continue
            info = collect(sp)
            if info.get("exit_kind") != "exited":
                stop_rest = True
        if stop_rest:
            for sp in list(pending):
                role, _ = pending[sp]
                cancel_set.add(role)
                sp.terminate_group(grace=2.0)
                collect(sp)
                cancelled.append(role)
            break
        if pending:
            time.sleep(0.05)

    for sp in list(pending):
        role, _ = pending[sp]
        cancel_set.add(role)
        sp.terminate_group(grace=2.0)
        collect(sp)
        cancelled.append(role)

    # A worker we cancelled after another one broke is collateral, not a fault.
    # Counting it as failed would blame the wrong worker for the scenario.
    failed = [r for r, i in infos.items()
              if i.get("exit_kind") not in ("exited",) and r not in cancel_set]
    leaked = [o.as_dict() for o in registry.owned()]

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
