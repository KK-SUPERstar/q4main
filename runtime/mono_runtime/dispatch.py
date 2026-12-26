"""Kernel/stage dispatch registry and frozen Q4_DISPATCH_M3 rule mirror."""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import Dict, List, Tuple

# Exact frozen table from candidate_dispatch/q4_dispatch_m3.py (2026-12-26).
Q4_DISPATCH_M3_TABLE = frozenset({
    (3, 2048, 6144), (3, 2048, 32), (3, 2048, 2048), (3, 2048, 4608),
    (3, 8192, 272), (3, 8192, 256), (3, 256, 8192), (4, 2048, 1024),
})
Q4_DISPATCH_M3_DEFAULT = False


def linear_dispatch_match(m: int, k: int, n: int, enabled: bool | None = None) -> bool:
    if enabled is None:
        enabled = os.getenv("Q4_DISPATCH_M3", "0") == "1"
    return bool(enabled) and (int(m), int(k), int(n)) in Q4_DISPATCH_M3_TABLE


def validate_dispatch_table() -> Dict:
    positives = [(3, 2048, 6144), (3, 2048, 32), (3, 2048, 2048), (3, 2048, 4608),
                 (3, 8192, 272), (3, 8192, 256), (3, 256, 8192), (4, 2048, 1024)]
    negatives = [(1, 2048, 6144), (2, 2048, 2048), (3, 2048, 640), (5, 2048, 1024)]
    return {
        "table_size": len(Q4_DISPATCH_M3_TABLE),
        "off_fallback_all_false": all(not linear_dispatch_match(*x, enabled=False) for x in positives),
        "on_positives_all_true": all(linear_dispatch_match(*x, enabled=True) for x in positives),
        "on_negatives_all_false": all(not linear_dispatch_match(*x, enabled=True) for x in negatives),
    }


@dataclass
class StageCounters:
    counts: Dict[str, int] = field(default_factory=dict)

    def bump(self, name: str, n: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + int(n)

    def snapshot(self) -> Dict[str, int]:
        return dict(sorted(self.counts.items()))

    def reset(self) -> None:
        self.counts.clear()


class RuntimeDispatcher:
    """Selects Mono target-layer stage kernels and keeps launch counters."""

    def __init__(self, *, use_host_ar: bool, fuse_qsa_hc_prep: bool):
        self.use_host_ar = bool(use_host_ar)
        self.fuse_qsa_hc_prep = bool(fuse_qsa_hc_prep)
        self.stages = StageCounters()

    def describe(self) -> Dict:
        return {
            "tp_comm": "hostar" if self.use_host_ar else "rccl",
            "qsa_hc_prep": "fused" if self.fuse_qsa_hc_prep else "separate",
            "gemm_dispatch": "vllm_modular_overlay_only(not in mono_split_kernels)",
        }