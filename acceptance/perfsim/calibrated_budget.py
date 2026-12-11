"""Decode budget rebuilt from the real read set, with every efficiency anchor
named.

The point is to stop quoting a single tok/s figure produced by mixing anchors
from different measurements. Here one read set (weight_audit.json, parsed from
the shipped shards) is swept across the bandwidth and launch costs that have
actually been measured on this hardware, and across the number of tokens a step
emits (MTP acceptance).

Per step with MTP on, the weights are streamed once and A tokens come out, so the
cost per emitted token is (base + mtp) / A. Launch and communication ride on the
same step and divide the same way.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Measured anchors on gfx936 BW (see acceptance/reports/roofline_model.md and
# docs/evidence/hardware/FREEZE_20261210_GFX936_RUNTIME.md).
BW_COPY_CEILING = 1350.0     # GB/s, HBM copy ceiling
BW_HC_MEASURED = 1220.0      # GB/s, hc_combine_norm (90% of ceiling)
BW_LMHEAD_GEMV = 1059.4      # GB/s, gemv N=248320 K=2048
BW_CONSERVATIVE = 450.0      # GB/s, B12 conservative tier

LAUNCHES_PER_STEP = 1218
AR_COUNT = 80
LAYER_AR_US = 10.0
BASE_ELEM_MS = 0.30
BASE_OTHER_MS = 0.43


def gib(x):
    return x / 2**30


def step_ms(per_rank_bytes, mtp_rank_bytes, bw_gbps, launch_us, A, overlap=True):
    w = per_rank_bytes + (mtp_rank_bytes if A > 1 else 0)
    t_weight = w / (bw_gbps * 1e9) * 1000.0
    t_launch = LAUNCHES_PER_STEP * launch_us / 1000.0
    t_comm = 0.0 if overlap else AR_COUNT * LAYER_AR_US / 1000.0
    t = t_launch + t_comm + t_weight + BASE_ELEM_MS + BASE_OTHER_MS
    return t, t_weight, t_launch, t_comm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", default="acceptance/perfsim/weight_audit.json")
    ap.add_argument("--out", default="acceptance/perfsim/calibrated_budget.json")
    args = ap.parse_args()

    a = json.loads(Path(args.audit).read_text())
    read = a["per_token_read"]
    per_rank = read["bytes_per_rank"]
    mtp_rank = read["mtp_layer_bytes"] // 2  # TP2 halves the MTP layer too

    rows = []
    for bw, bw_name in ((BW_CONSERVATIVE, "conservative_450"),
                        (BW_LMHEAD_GEMV, "lmhead_gemv_1059"),
                        (BW_HC_MEASURED, "hc_measured_1220"),
                        (BW_COPY_CEILING, "copy_ceiling_1350")):
        for launch_us, lname in ((5.0, "base_5us"), (2.0, "tuned_2us"),
                                 (0.66, "hipgraph_0.8ms")):
            for A, aname in ((1.0, "no_mtp"), (2.25, "mtp_accept_2.25")):
                t, tw, tl, tc = step_ms(per_rank, mtp_rank, bw, launch_us, A)
                rows.append({
                    "bandwidth": bw_name, "bw_gbps": bw,
                    "launch": lname, "launch_us": launch_us,
                    "tokens_per_step": aname,
                    "step_ms": round(t, 3),
                    "ms_per_token": round(t / A, 3),
                    "tok_s": round(1000.0 / (t / A), 2),
                    "weight_ms": round(tw, 3),
                    "launch_ms": round(tl, 3),
                    "comm_ms": round(tc, 3),
                })

    doc = {
        "schema": "calibrated-budget-v1",
        "read_set": {
            "bytes_per_rank": per_rank,
            "gib_per_rank": round(gib(per_rank), 4),
            "mtp_bytes_per_rank": mtp_rank,
            "source": "weight_audit.json (parsed from 33 shipped shards)",
        },
        "anchors": {
            "launches_per_step": LAUNCHES_PER_STEP,
            "ar_count": AR_COUNT,
            "layer_ar_us": LAYER_AR_US,
            "elem_ms": BASE_ELEM_MS,
            "other_ms": BASE_OTHER_MS,
        },
        "rows": rows,
    }
    Path(args.out).write_text(json.dumps(doc, indent=1))

    print(f"read set {gib(per_rank):.3f} GiB/rank/step, MTP +{gib(mtp_rank):.3f} GiB/rank")
    print(f"{'bw':22s}{'launch':14s}{'tokens':16s}{'ms/token':>10s}{'tok/s':>9s}")
    for r in rows:
        print(f"{r['bandwidth']:22s}{r['launch']:14s}{r['tokens_per_step']:16s}"
              f"{r['ms_per_token']:10.3f}{r['tok_s']:9.2f}")
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
