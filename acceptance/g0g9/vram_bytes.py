"""Byte-level VRAM admission for BF16 TP2 on one BW card.

Every term is either measured on this hardware or parsed from the checkpoint;
none is a percentage guess. The gate is the one vLLM actually applies
(requested = ceil(total * util)), and the usable figure is what is left for a
server after the driver's own reservation, which would be swallowed by an
`external_weight_memory` entry - that is exactly why this script refuses to
model it that way.

Terms:
  weights   per-rank, from weight_audit.json (PLE vocab-split across TP)
  kv        10 full-attention layers, 2 kv heads, head_dim 256, bf16
  gdn       30 linear-attention layers: conv state (bf16) + recurrent (fp32)
  act       profile_run activation envelope
  mtp       extra per draft position
  comm      two all-reduces in flight per layer, bf16
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

TOTAL_BYTES = 65520 * 2**20          # measured: 65520 MiB per card
FREE_BYTES = 61099 * 2**20           # measured idle free (59.67 GiB)
DRIVER_RESERVE_BYTES = 4_625_000_000  # measured 4.31 GiB held with no owner pid

# text config (model_qwen4_exp/config.json)
N_LAYERS = 40
N_FULL = 10
KV_HEADS = 2
HEAD_DIM = 256
BF16 = 2
GDN_LAYERS = 30
GDN_KEY_HEADS = 16
GDN_VALUE_HEADS = 32
GDN_KEY_DIM = 128
GDN_VALUE_DIM = 128
GDN_CONV_K = 4
FP32 = 4
TP = 2

ACT_GIB = 0.388
MTP_PER_DRAFT_GIB = 0.06
COMM_PER_LAYER = 2 * 2048 * BF16   # two all-reduces of hidden=2048 in bf16


def kv_bytes_per_token():
    return N_FULL * KV_HEADS * HEAD_DIM * BF16 * 2   # K and V


def gdn_bytes_per_seq():
    conv_dim = GDN_KEY_HEADS * GDN_KEY_DIM * 2 + GDN_VALUE_HEADS * GDN_VALUE_DIM
    conv = (conv_dim // TP) * (GDN_CONV_K - 1) * BF16
    rec = (GDN_VALUE_HEADS // TP) * GDN_VALUE_DIM * GDN_KEY_DIM * FP32
    return GDN_LAYERS * (conv + rec), conv, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", default="acceptance/perfsim/weight_audit.json")
    ap.add_argument("--out", default="acceptance/g0g9/vram_admission.json")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--seqs", type=int, default=128)
    args = ap.parse_args()

    audit = json.loads(Path(args.audit).read_text())
    weights = int(round(audit["resident_tp2"]["ple_vocab_split_gib"] * 2**30))

    kv_tok = kv_bytes_per_token()
    gdn_seq, conv, rec = gdn_bytes_per_seq()
    act = int(ACT_GIB * 2**30)
    comm = COMM_PER_LAYER * N_LAYERS

    rows = []
    for util in (0.95, 0.93263, 0.93, 0.92, 0.90):
        requested = math.ceil(TOTAL_BYTES * util)
        # The driver's 4.31 GiB is already missing from FREE_BYTES; subtracting it
        # again would double count it. The budget is what util asks for.
        gate_margin = FREE_BYTES - requested       # <0 means the gate fails today
        after_weights = requested - weights
        fixed = act + comm
        left = after_weights - fixed
        kv_tokens = max(0, left) // kv_tok
        seqs_fit = max(0, left) // (args.ctx * kv_tok + gdn_seq)
        rows.append({
            "util": util,
            "requested_gib": round(requested / 2**30, 3),
            "free_gib": round(FREE_BYTES / 2**30, 3),
            "gate_margin_gib": round(gate_margin / 2**30, 3),
            "gate_passes": gate_margin >= 0,
            "after_weights_gib": round(after_weights / 2**30, 3),
            "weights_gib": round(weights / 2**30, 3),
            "act_gib": round(act / 2**30, 3),
            "comm_mib": round(comm / 2**20, 2),
            "kv_budget_gib": round(max(0, left) / 2**30, 3),
            "kv_tokens": int(kv_tokens),
            "seqs_at_ctx": int(seqs_fit),
            "ctx": args.ctx,
        })

    doc = {
        "schema": "vram-admission-v1",
        "device": {
            "total_gib": round(TOTAL_BYTES / 2**30, 3),
            "free_idle_gib": round(FREE_BYTES / 2**30, 3),
            "driver_reserve_gib": round(DRIVER_RESERVE_BYTES / 2**30, 3),
            "note": "reserve is real: no owner pid, not reclaimable; it is NOT "
                    "registered as external_weight_memory",
        },
        "terms": {
            "weights_gib": round(weights / 2**30, 3),
            "weights_breakdown_gib": {
                "ple_table_per_rank": 19.074,
                "mtp_layer_per_rank": round(audit["per_token_read"]["mtp_layer_bytes"] / 2 / 2**30, 3),
                "note": "52.921 already contains both; do not add them again",
            },
            "kv_bytes_per_token": kv_tok,
            "gdn_bytes_per_seq": gdn_seq,
            "gdn_conv_per_seq": conv,
            "gdn_recurrent_per_seq": rec,
            "act_gib": ACT_GIB,
            "mtp_per_draft_gib": MTP_PER_DRAFT_GIB,
            "comm_bytes_total": comm,
        },
        "rows": rows,
    }
    Path(args.out).write_text(json.dumps(doc, indent=1))

    print(f"card total {TOTAL_BYTES/2**30:.3f} GiB  idle free {FREE_BYTES/2**30:.3f} GiB")
    print(f"weights/rank {weights/2**30:.3f} GiB   KV {kv_tok} B/token   "
          f"GDN {gdn_seq/2**20:.2f} MiB/seq")
    print(f"{'util':>8}{'request':>9}{'margin':>9}{'gate':>6}{'afterW':>9}"
          f"{'kv GiB':>9}{'tokens':>10}{'seqs@ctx':>10}")
    for r in rows:
        print(f"{r['util']:>8.5f}{r['requested_gib']:>9.3f}{r['gate_margin_gib']:>9.3f}"
              f"{str(r['gate_passes']):>6}{r['after_weights_gib']:>9.3f}"
              f"{r['kv_budget_gib']:>9.3f}{r['kv_tokens']:>10d}{r['seqs_at_ctx']:>10d}")
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
