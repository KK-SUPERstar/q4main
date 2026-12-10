#!/usr/bin/env python3
"""VRAM threshold gap recompute for the Qwen4-35B-A3B gfx936 TP2 admission gate.

Scope (see ``acceptance/reports/vram_threshold_gap.md``):

  * Caliber A — what vLLM actually does. ``gpu_memory_utilization`` multiplies
    the card's **total** memory to form the requested budget
    (``request_memory`` in ``vllm/v1/worker/utils.py``); startup then refuses if
    the current **free** memory is below that requested budget.
  * Caliber B — a hypothetical free-denominator rule, reported only to show
    what the numbers would look like if the multiplier used ``free`` instead
    of ``total``. vLLM does **not** use this rule.

All figures are per card, GiB (2**30 bytes). Pure stdlib, CPU-runnable.
Budget components default to the simulation figures from
``acceptance/reports/profile_run_budget.md`` (仿真推算, 待真机复核).

Evidence snapshot this script reproduces:

  * total 63.98 GiB  — G1 ``hardware.json`` / ``torch_devices.json``
    (``torch.cuda.get_device_properties(i).total_memory / 2**30``)
  * free  59.67 GiB  — G8 ``20261211-011300-G8/model.json`` admission cards
    (``torch.cuda.mem_get_info(i)[0] / 2**30``)
  * used  4.31 GiB   — total - free; no resident task process recorded
  * budget 48.208 GiB = weights 33.074 + KV 10.000 + GDN 3.838
    + activations 0.388 + graph 0.000 + engram 0.900 + other 0.008
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field

BYTES_PER_GIB = 2**30

# KV cache: 2 (K+V) * num_kv_heads(2) * head_dim(256) * bf16(2)
# * num_full_attn_layers(10) = 20,480 B/token (see acceptance/memory/budget.py).
DEFAULT_BYTES_PER_TOKEN = 2 * 2 * 256 * 2 * 10


@dataclass
class Budget:
    weights: float
    kv_cache: float
    gdn_state: float
    activations: float
    graph_pool: float
    engram: float
    other: float
    components: dict = field(default_factory=dict)

    @property
    def total(self) -> float:
        return round(
            self.weights + self.kv_cache + self.gdn_state + self.activations
            + self.graph_pool + self.engram + self.other, 3)

    @property
    def non_kv(self) -> float:
        return round(self.total - self.kv_cache, 3)


def recompute(total_gib: float, free_gib: float, util: float,
              budget: Budget, bytes_per_token: int,
              max_model_len: int, max_num_seqs: int) -> dict:
    # --- Caliber A: vLLM real rule (util * total, free must cover requested) ---
    requested_a = round(util * total_gib, 3)
    gate_shortfall_a = round(max(0.0, requested_a - free_gib), 3)
    budget_headroom_requested = round(requested_a - budget.total, 3)
    free_headroom_budget = round(free_gib - budget.total, 3)
    kv_room_requested = round(requested_a - budget.non_kv, 3)
    kv_room_free = round(free_gib - budget.non_kv, 3)
    allowed_reserve = round(total_gib * (1.0 - util), 3)
    preexisting_used = round(total_gib - free_gib, 3)
    reserve_excess = round(max(0.0, preexisting_used - allowed_reserve), 3)

    # --- Caliber B: hypothetical free-denominator rule (NOT vLLM) ---
    requested_b = round(util * free_gib, 3)
    budget_headroom_free_denom = round(requested_b - budget.total, 3)

    # --- Utilization that would let the real device pass vLLM's free check ---
    max_util_fit = round(free_gib / total_gib, 5)

    # --- KV cache demand and Path-1 (reduce demand) conversions ---
    kv_bytes = bytes_per_token * max_model_len * max_num_seqs
    kv_gib_actual = round(kv_bytes / BYTES_PER_GIB, 3)
    bytes_per_context_pos = bytes_per_token * max_num_seqs
    bytes_per_seq = bytes_per_token * max_model_len

    def free_by_len(target_gib: float) -> dict:
        target_bytes = target_gib * BYTES_PER_GIB
        delta_len = target_bytes / bytes_per_context_pos
        return {
            "target_gib": target_gib,
            "hold_num_seqs": max_num_seqs,
            "delta_max_model_len": round(delta_len, 1),
            "new_max_model_len": round(max_model_len - delta_len, 1),
            "bytes_per_context_position": bytes_per_context_pos,
        }

    def free_by_seqs(target_gib: float) -> dict:
        target_bytes = target_gib * BYTES_PER_GIB
        delta_seqs = target_bytes / bytes_per_seq
        return {
            "target_gib": target_gib,
            "hold_max_model_len": max_model_len,
            "delta_max_num_seqs": round(delta_seqs, 1),
            "new_max_num_seqs": round(max_num_seqs - delta_seqs, 1),
            "bytes_per_seq": bytes_per_seq,
        }

    return {
        "inputs": {
            "total_gib": total_gib,
            "free_gib": free_gib,
            "preexisting_used_gib": preexisting_used,
            "gpu_memory_utilization": util,
            "max_model_len": max_model_len,
            "max_num_seqs": max_num_seqs,
            "bytes_per_token_kv": bytes_per_token,
        },
        "budget": {
            "components": {
                "weights": budget.weights,
                "kv_cache": budget.kv_cache,
                "gdn_state": budget.gdn_state,
                "activations": budget.activations,
                "graph_pool": budget.graph_pool,
                "engram": budget.engram,
                "other": budget.other,
            },
            "total_gib": budget.total,
            "non_kv_gib": budget.non_kv,
            "kv_cache_gib_at_config": kv_gib_actual,
            "components_sum_check": round(
                sum(budget.components.values()), 3) == budget.total,
        },
        "caliber_A_total_denominator_vllm_real": {
            "rule": "requested = util * total_memory; startup refuses if "
                    "free_memory < requested_memory",
            "requested_gib": requested_a,
            "free_gib": free_gib,
            "gate_shortfall_gib": gate_shortfall_a,
            "gate_pass": free_gib >= requested_a,
            "budget_fits_requested": budget.total <= requested_a,
            "budget_headroom_vs_requested_gib": budget_headroom_requested,
            "budget_fits_free": budget.total <= free_gib,
            "free_headroom_vs_budget_gib": free_headroom_budget,
            "kv_room_requested_gib": kv_room_requested,
            "kv_room_free_gib": kv_room_free,
            "allowed_reserve_gib": allowed_reserve,
            "reserve_excess_gib": reserve_excess,
        },
        "caliber_B_free_denominator_hypothetical": {
            "rule": "hypothetical only; vLLM does not multiply free memory",
            "requested_gib": requested_b,
            "budget_headroom_gib": budget_headroom_free_denom,
            "budget_fits": budget.total <= requested_b,
        },
        "fit_verdict": {
            "budget_total_gib": budget.total,
            "fits_in_measured_free": budget.total <= free_gib,
            "passes_vllm_admission_gate": free_gib >= requested_a,
            "admission_shortfall_gib_per_card": gate_shortfall_a,
            "max_utilization_to_pass_free_check": max_util_fit,
        },
        "path1_demand_reduction": {
            "note": "KV scales linearly with max_model_len * max_num_seqs. "
                    "Reducing demand does not change the pre-startup free "
                    "sample used by the gate; it only widens post-load headroom.",
            "kv_per_context_position_mib": round(
                bytes_per_context_pos / 2**20, 3),
            "kv_per_seq_mib": round(bytes_per_seq / 2**20, 3),
            "free_gate_shortfall_by_len": free_by_len(gate_shortfall_a),
            "free_gate_shortfall_by_seqs": free_by_seqs(gate_shortfall_a),
        },
    }


def _default_budget() -> Budget:
    comps = {
        "weights": 33.074,
        "kv_cache": 10.000,
        "gdn_state": 3.838,
        "activations": 0.388,
        "graph_pool": 0.000,
        "engram": 0.900,
        "other": 0.008,
    }
    b = Budget(**comps, components=dict(comps))
    return b


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--total", type=float, default=63.98)
    ap.add_argument("--free", type=float, default=59.67)
    ap.add_argument("--util", type=float, default=0.95)
    ap.add_argument("--weights", type=float, default=33.074)
    ap.add_argument("--kv", type=float, default=10.000)
    ap.add_argument("--gdn", type=float, default=3.838)
    ap.add_argument("--activations", type=float, default=0.388)
    ap.add_argument("--graph", type=float, default=0.000)
    ap.add_argument("--engram", type=float, default=0.900)
    ap.add_argument("--other", type=float, default=0.008)
    ap.add_argument("--bytes-per-token", type=int, default=DEFAULT_BYTES_PER_TOKEN)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--out", default=None, help="write machine-readable JSON here")
    args = ap.parse_args()

    comps = {
        "weights": args.weights,
        "kv_cache": args.kv,
        "gdn_state": args.gdn,
        "activations": args.activations,
        "graph_pool": args.graph,
        "engram": args.engram,
        "other": args.other,
    }
    budget = Budget(**comps, components=comps)

    result = recompute(args.total, args.free, args.util, budget,
                       args.bytes_per_token, args.max_model_len,
                       args.max_num_seqs)

    # Self-check: components must add up to the reported total.
    assert result["budget"]["components_sum_check"], "budget components do not sum"

    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
