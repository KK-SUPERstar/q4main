"""Weight ledger: what the checkpoint holds, what stays resident per card, and
what one decode token actually reads.

Only safetensors headers are parsed, so no GPU and no weight load is involved.
Every number is derived from the shipped 33 shards; the model card's "35B-A3B"
label does not match them and is not used as an input.

Two different quantities are reported, and confusing them is what made the
earlier budget wrong:

  resident   bytes that must sit in HBM for the server to answer at all
  per_token  bytes that must cross HBM for each decoded token

The PLE n-gram table is 36% of the checkpoint and dominates `resident`, but a
token touches only a handful of its rows, so it contributes almost nothing to
`per_token`.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import struct
from pathlib import Path

DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4,
    "I16": 2, "I8": 1, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1,
}


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def classify(name):
    if "ngram_embedding" in name:
        return "ple_table"
    if ".ple." in name:
        return "ple_small"
    if "mtp" in name:
        return "mtp"
    if name.startswith("lm_head"):
        return "lm_head"
    if "embed_tokens" in name:
        return "embed"
    if "experts." in name and "shared_expert" not in name:
        return "moe_routed"
    if "shared_expert" in name:
        return "moe_shared"
    if "mlp.gate.weight" in name:
        return "moe_router"
    if name.startswith("model.visual") or "visual." in name:
        return "vision"
    if "linear_attn" in name:
        return "gdn"
    if "self_attn" in name:
        return "qsa"
    if "hyper_connection" in name:
        return "hc"
    if "norm" in name:
        return "norm"
    return "other"


def layer_of(name):
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/public/home/ac9nhstknb/qwen4_vllm/model_qwen4_exp")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--ngram-heads", type=int, default=16,
                    help="(ngram_size-1) * heads_per_ngram = 2 * 8")
    ap.add_argument("--out", default="acceptance/perfsim/weight_audit.json")
    args = ap.parse_args()

    shards = sorted(Path(args.weights).glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"no shards under {args.weights}")

    tensors = {}
    for s in shards:
        for k, v in read_header(s).items():
            if k == "__metadata__":
                continue
            tensors[k] = (v["dtype"], tuple(v["shape"]))

    def nbytes(dtype, shape):
        n = 1
        for d in shape:
            n *= d
        return n * DTYPE_BYTES.get(dtype, 2), n

    group_bytes = collections.Counter()
    group_params = collections.Counter()
    group_dtypes = collections.defaultdict(collections.Counter)
    per_layer = collections.defaultdict(collections.Counter)
    total_bytes = total_params = 0
    for name, (dt, shape) in tensors.items():
        b, n = nbytes(dt, shape)
        g = classify(name)
        group_bytes[g] += b
        group_params[g] += n
        group_dtypes[g][dt] += b
        total_bytes += b
        total_params += n
        li = layer_of(name)
        if li is not None:
            per_layer[li][g] += b

    routed_layers = [i for i in per_layer if per_layer[i]["moe_routed"]]
    routed_bytes = group_bytes["moe_routed"]
    routed_per_layer = routed_bytes / max(len(routed_layers), 1)

    # ---- resident per card -------------------------------------------------
    # Two layouts are possible and they differ by ~19 GiB, so both are reported
    # rather than picking one silently.
    dense_groups = ["embed", "lm_head", "gdn", "qsa", "hc", "moe_routed",
                    "moe_shared", "moe_router", "norm", "mtp", "other",
                    "ple_small", "vision"]
    split_total = sum(group_bytes[g] for g in dense_groups)
    ple = group_bytes["ple_table"]
    resident_split = split_total / args.tp + ple / args.tp
    resident_repl = split_total / args.tp + ple

    # ---- per-token read ----------------------------------------------------
    # The vision tower is resident but never touched by a text decode step;
    # embed_tokens and the PLE table are lookups, so only their rows are read.
    dense_parts = ["gdn", "qsa", "hc", "moe_shared", "moe_router", "norm",
                   "other", "ple_small"]
    read_dense = sum(group_bytes[g] for g in dense_parts)
    read_rest = group_bytes["lm_head"]
    experts_per_rank = args.experts / args.tp
    read_experts_total = routed_bytes * (args.topk / args.experts)
    read_experts_rank = routed_bytes * (args.topk / args.experts) / args.tp
    ple_row_bytes = args.ngram_heads * (args.hidden // args.ngram_heads) * 2
    mtp_bytes = group_bytes["mtp"]
    token_total = read_dense + read_rest + read_experts_total + ple_row_bytes
    token_rank = (read_dense / args.tp + read_rest / args.tp
                  + read_experts_rank + ple_row_bytes / args.tp)

    # ---- communication -----------------------------------------------------
    vocab = 248320
    comm_per_layer = 2 * args.hidden * 2
    comm_layers = comm_per_layer * len(routed_layers)
    comm_head = (vocab - vocab // args.tp) * 2
    comm_ple = ple_row_bytes - ple_row_bytes // args.tp

    report = {
        "schema": "weight-audit-v2",
        "weights_dir": str(args.weights),
        "shards": len(shards),
        "tensors": len(tensors),
        "total_bytes": total_bytes,
        "total_params": total_params,
        "checkpoint_gib": round(total_bytes / 2**30, 3),
        "groups": {g: {"bytes": group_bytes[g],
                       "gib": round(group_bytes[g] / 2**30, 3),
                       "params": group_params[g],
                       "share_pct": round(100 * group_bytes[g] / total_bytes, 2),
                       "dtypes": dict(group_dtypes[g])}
                   for g in sorted(group_bytes)},
        "routed_experts": {
            "layers": len(routed_layers),
            "bytes_per_layer": int(routed_per_layer),
            "experts_per_layer": args.experts,
            "topk": args.topk,
        },
        "resident_tp2": {
            "ple_vocab_split_gib": round(resident_split / 2**30, 3),
            "ple_replicated_gib": round(resident_repl / 2**30, 3),
            "layout": "PLEVocabParallelEmbedding -> vocab split across TP",
        },
        "per_token_read": {
            "bytes_total": int(token_total),
            "gib_total": round(token_total / 2**30, 4),
            "bytes_per_rank": int(token_rank),
            "gib_per_rank": round(token_rank / 2**30, 4),
            "breakdown": {
                "dense_all_layers": int(read_dense),
                "lm_head": int(read_rest),
                "routed_experts": int(read_experts_total),
                "ple_rows": int(ple_row_bytes),
            },
            "mtp_layer_bytes": int(mtp_bytes),
            "mtp_enabled_gib_total": round((token_total + mtp_bytes) / 2**30, 4),
            "mtp_enabled_gib_per_rank": round((token_rank + mtp_bytes / args.tp) / 2**30, 4),
            "share_of_checkpoint_pct": round(100 * token_total / total_bytes, 2),
        },
        "tp2_comm": {
            "per_layer_bytes": comm_per_layer,
            "all_layers_bytes": comm_layers,
            "head_gather_bytes": comm_head,
            "ple_gather_bytes": comm_ple,
            "total_bytes": comm_layers + comm_head + comm_ple,
        },
        "notes": [
            "resident is what the card must hold; per_token is what a decode step streams",
            "expert read scales top-k/256; TP2 puts 128 experts on each rank",
            "dense TP split assumes an even halving; real column/row splits differ per matrix",
            "PLE rows per token: one row per n-gram head (16 heads x 128 dims)",
        ],
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1, sort_keys=True)

    print(f"shards={len(shards)} tensors={len(tensors)} "
          f"checkpoint={report['checkpoint_gib']} GiB  params={total_params/1e9:.2f}B")
    for g, v in report["groups"].items():
        print(f"  {g:10s} {v['gib']:9.3f} GiB {v['share_pct']:6.2f}%  {v['params']/1e9:7.3f}B  {v['dtypes']}")
    r = report["resident_tp2"]
    print(f"resident/card  split={r['ple_vocab_split_gib']:.3f} GiB  replicated={r['ple_replicated_gib']:.3f} GiB")
    p = report["per_token_read"]
    print(f"per-token read total={p['gib_total']:.4f} GiB  per-rank={p['gib_per_rank']:.4f} GiB")
    for k, v in p["breakdown"].items():
        print(f"   {k:20s} {v/2**20:8.1f} MiB")
    c = report["tp2_comm"]
    print(f"TP2 comm {c['total_bytes']/2**10:.1f} KiB "
          f"({c['all_layers_bytes']/2**10:.1f} layer + {c['head_gather_bytes']/2**10:.1f} head "
          f"+ {c['ple_gather_bytes']/2**10:.1f} ple)")
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
