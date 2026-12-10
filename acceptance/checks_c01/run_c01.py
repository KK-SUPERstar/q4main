#!/usr/bin/env python3
"""C01/C02 driver: full regression, concurrency, 5-round stress, injection.

Runs entirely on CPU (--gres=none); no model weights, no device, no DCU.
Evidence lands under acceptance/checks_c01/. Machine-readable summary:
acceptance/checks_c01/run_summary.json
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "/public/home/ac9nhstknb/q4main"
Q4PY = "/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10"
Q4SP = "/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages"
CHK = Path(REPO) / "acceptance/checks_c01"
REG = CHK / "regression"
RND = CHK / "rounds"

env = os.environ.copy()
env["PYTHONPATH"] = f"{REPO}:{Q4SP}:{REPO}/acceptance"
env["PYTHONDONTWRITEBYTECODE"] = "1"
env["OMP_NUM_THREADS"] = "1"
env["MKL_NUM_THREADS"] = "1"
env["PYTHONFAULTHANDLER"] = "1"

N_WORKERS = 8
ROUNDS = 5

INCLUDE_PREFIX = (
    "acceptance/g0g9/checks/",
    "acceptance/ops_cpu/",
    "acceptance/model/",
    "acceptance/memory/",
    "acceptance/tests/",
    "runtime/tests/",
)
EXCLUDE = {
    "acceptance/checks_boltops/": "another agent's WIP suite (C01 does not own)",
    "acceptance/checks_b12/": "another agent's WIP suite (C01 does not own)",
    "acceptance/g0g9/tests_rootlegacy_0121/":
        "rotted legacy snapshot: its sim runner hangs the runner on hang/SIGKILL "
        "workers (defect D-legacy); see report",
    "acceptance/tools/g_gate/": "another agent's WIP suite (C01 does not own)",
}
CHILD_MARKERS = ("fake_worker.py", "worker_probe.py", "fake_enginecore.py")


def shard(files, n):
    chunks = [[] for _ in range(n)]
    for i, f in enumerate(files):
        chunks[i % n].append(f)
    return [c for c in chunks if c]


def run_pytest(files, junit, log, tag):
    cmd = [Q4PY, "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider",
           f"--junitxml={junit}", *files]
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
    el = time.monotonic() - t0
    Path(log).write_text(p.stdout + "\n--- STDERR ---\n" + p.stderr)
    return {"tag": tag, "rc": p.returncode, "elapsed_s": round(el, 3),
            "n_files": len(files), "log": log, "junit": junit}


def _all_files():
    files = sorted(
        glob.glob(str(Path(REPO) / "acceptance/**/test_*.py"), recursive=True)
        + glob.glob(str(Path(REPO) / "runtime/tests/test_*.py"))
    )
    return [os.path.relpath(f, REPO) for f in files]


def discover():
    included, excluded = [], []
    for f in _all_files():
        reason = next((v for k, v in EXCLUDE.items() if f.startswith(k)), None)
        if reason:
            excluded.append({"file": f, "reason": reason})
        elif f.startswith(INCLUDE_PREFIX):
            included.append(f)
        else:
            excluded.append({"file": f, "reason": "out of C01 scope"})
    return included, excluded


def orphan_count():
    out = subprocess.run(["ps", "-eo", "pid,cmd"], capture_output=True,
                        text=True).stdout
    n = 0
    for line in out.splitlines():
        if any(m in line for m in CHILD_MARKERS) and "ps -eo" not in line:
            n += 1
    return n


def outcomes_by_test(xml_files):
    import xml.etree.ElementTree as ET
    out = {}
    for xml in xml_files:
        tree = ET.parse(xml)
        for tc in tree.iter("testcase"):
            key = f"{tc.get('classname')}::{tc.get('name')}"
            if tc.find("failure") is not None or tc.find("error") is not None:
                o = "failed"
            elif tc.find("skipped") is not None:
                o = "skipped"
            else:
                o = "passed"
            out[key] = o
    return out


def parallel_run(files, workdir, tag, n_workers=N_WORKERS):
    """Split files into shards, run in parallel; return (results, per-test map)."""
    workdir.mkdir(parents=True, exist_ok=True)
    chunks = shard(files, n_workers)
    results, xmls = [], []
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = []
        for i, chunk in enumerate(chunks):
            junit = str(workdir / f"shard{i}.xml")
            log = str(workdir / f"shard{i}.log")
            futs.append(ex.submit(run_pytest, chunk, junit, log, f"{tag}-s{i}"))
            xmls.append(junit)
        for f in futs:
            results.append(f.result())
    return results, outcomes_by_test(xmls)


def main():
    CHK.mkdir(parents=True, exist_ok=True)
    REG.mkdir(exist_ok=True)
    RND.mkdir(exist_ok=True)
    files, excluded = discover()

    summary = {
        "head": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                               capture_output=True, text=True).stdout.strip(),
        "head_full": subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"],
                                    capture_output=True, text=True).stdout.strip(),
        "host": os.uname().nodename,
        "nproc": os.cpu_count(),
        "glibc": subprocess.run(["ldd", "--version"], capture_output=True,
                                text=True).stdout.splitlines()[0],
        "test_files": files,
        "n_test_files": len(files),
        "excluded_files": excluded,
        "orphans_initial": orphan_count(),
    }

    # ---- C01: full regression, parallel shards ----------------------------
    print(f"[c01] discovered {len(files)} test files")
    reg_results, reg_outcomes = parallel_run(files, REG, "reg")
    summary["regression"] = {"shards": reg_results, "outcomes": reg_outcomes}
    subprocess.run([Q4PY, str(CHK / "collect_results.py"), str(REG),
                    str(CHK / "regression_summary.json"), "regression"], env=env)

    # ---- C02: concurrency, two disjoint halves ----------------------------
    half = len(files) // 2
    halves = [files[:half], files[half:]]
    conc_results = []
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_pytest, halves[0], str(CHK / "conc_a.xml"),
                          str(CHK / "conc_a.log"), "conc_a")]
        futs.append(ex.submit(run_pytest, halves[1], str(CHK / "conc_b.xml"),
                              str(CHK / "conc_b.log"), "conc_b"))
        for f in futs:
            conc_results.append(f.result())
    summary["concurrency"] = {
        "results": conc_results,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "orphans": orphan_count(),
    }

    # ---- C02: 5-round stress, each round sharded parallel -----------------
    rounds = []
    round_outcomes = []
    for r in range(1, ROUNDS + 1):
        rdir = RND / f"round{r}"
        res, outcomes = parallel_run(files, rdir, f"round{r}")
        rounds.append({"round": r, "results": res,
                        "elapsed_s": round(sum(x["elapsed_s"] for x in res), 3)})
        round_outcomes.append(outcomes)
    summary["stress"] = {"rounds": rounds, "orphans": orphan_count()}

    # flaky: any test whose outcome differs across rounds
    all_tests = {k for o in round_outcomes for k in o}
    flaky = []
    for k in sorted(all_tests):
        vals = [o.get(k, "absent") for o in round_outcomes]
        if len(set(vals)) > 1:
            flaky.append({"test": k, "outcomes": vals})
    summary["flaky"] = flaky

    # collect per-round summaries
    stress_totals = []
    for r in range(1, ROUNDS + 1):
        rdir = RND / f"round{r}"
        subprocess.run([Q4PY, str(CHK / "collect_results.py"), str(rdir),
                        str(CHK / f"stress_round{r}.json"), f"stress_r{r}"], env=env)
        stress_totals.append(rdir)
    subprocess.run([Q4PY, str(CHK / "collect_results.py"), str(RND),
                    str(CHK / "stress_summary.json"), "stress"], env=env)

    # ---- C02: fault injection --------------------------------------------
    inj = subprocess.run([Q4PY, str(CHK / "inject_probe.py")],
                        cwd=REPO, env=env, capture_output=True, text=True)
    summary["injection"] = {
        "rc": inj.returncode,
        "stdout": inj.stdout[-500:],
        "stderr": inj.stderr[-500:],
        "orphans": orphan_count(),
    }

    summary["orphans_final"] = orphan_count()
    (CHK / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1))
    print("[c01] done. orphans_final=", summary["orphans_final"],
          "flaky=", len(flaky))


if __name__ == "__main__":
    main()
