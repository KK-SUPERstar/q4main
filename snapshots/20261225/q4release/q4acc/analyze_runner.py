#!/usr/bin/env python3
"""Summarize q4 runner-level step ledger JSONL.

These are worker RPC/GPU event timings, not per-kernel GPU profiles.
"""
import argparse, glob, json, os, statistics as st
import numpy as np


def pct(x, q):
    return float(np.percentile(np.asarray(x, dtype=float), q)) if x else float("nan")


def med(x):
    return st.median(x) if x else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--tail", type=int, default=0)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.dir, "step_*.jsonl")))
    groups = {}
    for f in files:
        role = os.path.basename(f).split("_pid")[0]
        rows = []
        for line in open(f):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("phase") != "step":
                continue
            m = r.get("m")
            if not isinstance(m, int) or not (1 <= m <= 8):
                continue
            rows.append(r)
        if args.tail and len(rows) > args.tail:
            rows = rows[-args.tail:]
        if rows:
            groups[role] = rows

    if not groups:
        print("no decode step records")
        return

    allrows = [r for rs in groups.values() for r in rs]
    print(f"files={len(files)} decode_steps={len(allrows)}")
    hdr = ["role", "n", "m_med", "full", "exec_host_p50_ms",
           "sample_host_p50_ms", "exec_gpu_p50_ms", "exec_gpu_p95_ms",
           "sample_gpu_p50_ms", "sample_gpu_p95_ms",
           "gpu_step_p50_ms", "gpu_step_p95_ms"]
    print("\t".join(hdr))
    for role, rows in sorted(groups.items()):
        def vals(k):
            return [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        eg = vals("exec_gpu_ms")
        sg = vals("sample_gpu_ms")
        step_gpu = vals("step_gpu_ms")
        print("\t".join(str(x) for x in [
            role, len(rows), med(vals("m")),
            med([1 if r.get("full_cg") else 0 for r in rows]),
            med(vals("exec_host_us")) / 1e3,
            med(vals("sample_host_us")) / 1e3,
            med(eg), pct(eg, 95), med(sg), pct(sg, 95),
            med(step_gpu), pct(step_gpu, 95),
        ]))

    print("Stage intervals overlap: head inside verify, drafts inside propose.")
    print("role  stage  samples  p50_ms  p95_ms")
    for role, rows in sorted(groups.items()):
        for label in ("target", "handoff", "verify", "head", "propose", "draft0", "draft_next",
                      "commit", "draft_metadata", "between_steps"):
            key = label + "_gpu_ms"
            values = [r[key] for r in rows if r.get(key) is not None]
            print(role, label, len(values), round(med(values), 4), round(pct(values, 95), 4))

    # M breakdown across ranks
    bym = {}
    for r in allrows:
        bym.setdefault(r["m"], []).append(r)
    print("\nby M (merged ranks):")
    print("M\tn\texec_gpu_p50\tsample_gpu_p50\tgpu_step_p50\tgpu_step_p95")
    for m, rows in sorted(bym.items()):
        eg = [r["exec_gpu_ms"] for r in rows if r.get("exec_gpu_ms") is not None]
        sg = [r["sample_gpu_ms"] for r in rows if r.get("sample_gpu_ms") is not None]
        tot = [r["step_gpu_ms"] for r in rows if r.get("step_gpu_ms") is not None]
        print(f"{m}\t{len(rows)}\t{med(eg):.3f}\t{med(sg):.3f}\t"
              f"{med(tot):.3f}\t{pct(tot,95):.3f}")

    # closure note: host RPC walls are async CPU times, not expected to sum to GPU.
    eh = [r["exec_host_us"] / 1e3 for r in allrows if r.get("exec_host_us")]
    sh = [r["sample_host_us"] / 1e3 for r in allrows if r.get("sample_host_us")]
    print(f"\nCPU host wall median: execute={med(eh):.3f} ms "
          f"sample={med(sh):.3f} ms (async enqueue/host wait; not GPU closure)")


if __name__ == "__main__":
    main()
