#!/usr/bin/env python3
"""Aggregate Q4 step-ledger JSONL from one or more rank/pid files.

Host-side regions only (perf_counter around Python forward calls).
For each (pid, m_rows) group reports count, wall median/p95 and the
mutually-exclusive decomposition:
  child_sum_ns = ple + hc_attn + hc_mlp + (gdn|qsa|fullattn) + moe
  layer_glue_ns, outside_layers_ns
All values in microseconds. Prefill (large M) is separated from decode.
"""
import argparse
import glob
import json
import os
import statistics as st

import numpy as np

BUCKETS = ["ple_ns", "hc_attn_ns", "hc_mlp_ns", "gdn_ns", "qsa_ns",
           "fullattn_ns", "moe_ns", "layer_glue_ns", "outside_layers_ns"]


def pct(xs, q):
    if not xs:
        return float("nan")
    return float(np.percentile(np.asarray(xs, dtype=np.float64), q)) / 1e3


def med(xs):
    return st.median(xs) / 1e3 if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="jsonl files or glob/dir")
    ap.add_argument("--max-m", type=int, default=8,
                    help="decode group upper bound for summary")
    ap.add_argument("--tail", type=int, default=0,
                    help="use only last N records per pid/m group (warmup)")
    args = ap.parse_args()

    files = []
    for p in args.paths:
        if os.path.isdir(p):
            files += glob.glob(os.path.join(p, "*.jsonl"))
        elif any(c in p for c in "*?["):
            files += glob.glob(p)
        else:
            files.append(p)
    files = sorted(set(files))

    groups = {}
    total = 0
    for f in files:
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                total += 1
                m = r.get("m_rows")
                key = (os.path.basename(f), m)
                g = groups.setdefault(key, [])
                g.append(r)

    print(f"files={len(files)} records={total}")
    rows = []
    for (fname, m), recs in sorted(groups.items(),
                                   key=lambda kv: (str(kv[0][1]))):
        if args.tail and len(recs) > args.tail:
            recs = recs[-args.tail:]
        walls = [r.get("wall_ns", 0) for r in recs]
        n = len(recs)
        closure_err = []
        for r in recs:
            lhs = r.get("wall_ns", 0)
            rhs = (r.get("child_sum_ns", 0)
                   + r.get("layer_glue_ns", 0)
                   + r.get("outside_layers_ns", 0))
            if lhs:
                closure_err.append(abs(lhs - rhs) / lhs)
        row = {
            "file": fname, "m": m, "n": n,
            "wall_med_us": med(walls), "wall_p95_us": pct(walls, 95),
            "wall_max_us": max(walls) / 1e3 if walls else float("nan"),
            "closure_max_rel": max(closure_err) if closure_err else float("nan"),
        }
        for b in BUCKETS:
            vals = [r.get(b, 0) for r in recs]
            row[b.replace("_ns", "_med_us")] = med(vals)
        # layer count and per-layer moe/attn for sanity
        row["layers_n_med"] = med([r.get("layers_n", 0) for r in recs]) * 1e3
        rows.append(row)

    hdr = ["file", "m", "n", "wall_med_us", "wall_p95_us",
           "moe_med_us", "gdn_med_us", "qsa_med_us", "fullattn_med_us",
           "hc_attn_med_us", "hc_mlp_med_us", "ple_med_us",
           "glue_med_us", "outside_med_us", "closure_max_rel"]
    print("\t".join(hdr))
    for r in rows:
        if isinstance(r["m"], int) and r["m"] > args.max_m:
            tag = "PREFILL?"
        else:
            tag = ""
        print("\t".join(
            f"{r[k]:.1f}" if isinstance(r.get(k), float) else str(r.get(k))
            for k in hdr) + (f"\t{tag}" if tag else ""))

    # Aggregate decode (m<=max_m) across all ranks/pids, last tail per group.
    dec = []
    for (fname, m), recs in groups.items():
        if isinstance(m, int) and 1 <= m <= args.max_m:
            if args.tail and len(recs) > args.tail:
                recs = recs[-args.tail:]
            dec.extend(recs)
    if dec:
        print("\n== ALL DECODE GROUPS MERGED "
              f"(m<={args.max_m}, n={len(dec)}) ==")
        w = [r["wall_ns"] for r in dec]
        print(f"wall median={med(w):.1f}us p95={pct(w,95):.1f}us "
              f"mean={sum(w)/len(w)/1e3:.1f}us")
        for b in ["moe_ns", "gdn_ns", "qsa_ns", "fullattn_ns",
                  "hc_attn_ns", "hc_mlp_ns", "ple_ns",
                  "layer_glue_ns", "outside_layers_ns"]:
            vals = [r.get(b, 0) for r in dec]
            share = (sum(vals) / sum(w)) if sum(w) else float("nan")
            print(f"  {b:20s} med={med(vals):8.1f}us "
                  f"mean_share={share*100:5.1f}%")


if __name__ == "__main__":
    main()
