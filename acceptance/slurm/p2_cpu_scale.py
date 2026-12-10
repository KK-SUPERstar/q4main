"""How many cores did --cpus-per-task actually buy?

The regression job asked for 4 CPUs and reported nproc=1, with 25 s of CPU time
spread over 59 s of wall clock - about 0.43 of a core. That is either a binding
policy (Slurm hands the task one core and reserves the rest) or a cgroup limit,
and the two are told apart by reading what the kernel says, not by inference.

This script reports the facts first (allocation, affinity mask, cgroup cpuset,
Cpus_allowed_list), then measures what they are worth: the same fixed workload
run at increasing process counts and, separately, at increasing thread counts
using hashlib, which releases the GIL and therefore measures cores rather than
the interpreter lock.

Speedup is measured against the single-worker time from the same run, so a slow
node does not look like a broken allocation.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import sys
import threading
import time


def cgroup_cpuset():
    """Effective cpuset from cgroup v2 or v1, whichever this node uses."""
    for path in ("/sys/fs/cgroup/cpuset.cpus.effective",
                 "/sys/fs/cgroup/cpuset/cpuset.effective_cpus",
                 "/sys/fs/cgroup/cpuset/cpuset.cpus"):
        try:
            with open(path) as f:
                return path, f.read().strip()
        except OSError:
            continue
    return None, None


def cpu_allowed_list():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("Cpus_allowed_list"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def env_facts():
    path, cpuset = cgroup_cpuset()
    return {
        "host": os.uname().nodename,
        "nproc": os.cpu_count(),
        "affinity": len(os.sched_getaffinity(0)),
        "affinity_list": sorted(os.sched_getaffinity(0)),
        "cpu_allowed_list": cpu_allowed_list(),
        "cgroup_file": path,
        "cgroup_cpuset": cpuset,
        "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_")},
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
    }


def _proc_work(iters):
    x = 12345
    for _ in range(iters):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
    return x


_BLOB = os.urandom(128 * 1024)


def _thread_work(iters):
    # zlib releases the GIL for the duration of the call, so this measures cores
    # rather than the interpreter lock. Hashing 32-byte digests did not: the
    # per-call overhead dominated and the result looked serial even on 4 cores.
    import zlib
    n = 0
    for _ in range(iters):
        n ^= len(zlib.compress(_BLOB, 6))
    return n


def time_procs(n, iters):
    """Total work is fixed: each of n workers does iters/n.

    Handing every worker the full workload measures throughput, not scaling -
    a perfect 4-core run then finishes in the same wall time as a 1-core run and
    the naive speedup reads 1.0. Splitting the same total is what makes
    `speedup = t(1) / t(n)` mean "how many cores did I really get".
    """
    share = max(1000, iters // n)
    ctx = mp.get_context("fork")
    t0 = time.perf_counter()
    ps = [ctx.Process(target=_proc_work, args=(share,)) for _ in range(n)]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    return time.perf_counter() - t0


def time_threads(n, iters):
    share = max(1000, iters // n)
    t0 = time.perf_counter()
    ts = [threading.Thread(target=_thread_work, args=(share,)) for _ in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return time.perf_counter() - t0


def calibrate(fn, target_s=1.5):
    """Pick an iteration count that costs about target_s at n=1.

    Starting high is not merely wasteful here: one zlib pass over 128 KiB is
    around a millisecond, so a first guess of 200k iterations would have spent
    minutes before the first correction. The probe starts small and scales once.
    """
    iters = 5 if fn is time_threads else 1_000_000
    for _ in range(5):
        took = fn(1, iters)
        if took <= 0:
            break
        if abs(took - target_s) < 0.25:
            return iters
        iters = max(1, int(iters * target_s / took))
    return iters


def scale(fn, iters, counts):
    out = {}
    for n in counts:
        best = min(fn(n, iters) for _ in range(2))
        out[n] = round(best, 3)
    base = out.get(1) or min(out.values())
    return {str(n): {"seconds": t, "total_iters": iters,
                     "speedup": round(base / t, 2),
                     "efficiency": round(base / t / n, 2)}
            for n, t in out.items()}


def main():
    requested = int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1)
    facts = env_facts()

    counts = [n for n in (1, 2, 4, 8, 16, 32) if n <= max(requested, 1)]
    if requested + 1 <= 32:
        counts.append(requested + 1)  # one more than paid for, to expose a cap

    p_iters = calibrate(time_procs)
    t_iters = calibrate(time_threads)

    res = {
        "requested_cpus": requested,
        "facts": facts,
        "calibration": {"proc_iters": p_iters, "thread_iters": t_iters},
        "processes": scale(time_procs, p_iters, counts),
        "threads": scale(time_threads, t_iters, counts),
        "threads_note": ("zlib holds the GIL for this buffer size, so these "
                         "numbers bound the interpreter, not the core count; "
                         "only the process rows measure cores"),
    }

    print(json.dumps(res, indent=2))

    print("\n== summary ==", file=sys.stderr)
    print(f"host={facts['host']} requested={requested} nproc={facts['nproc']} "
          f"affinity={facts['affinity']} cpuset={facts['cgroup_cpuset']}",
          file=sys.stderr)
    for label in ("processes", "threads"):
        row = res[label]
        print(f"{label:10s} " + "  ".join(
            f"n={n}:{v['seconds']}s x{v['speedup']}" for n, v in row.items()),
            file=sys.stderr)


if __name__ == "__main__":
    main()
