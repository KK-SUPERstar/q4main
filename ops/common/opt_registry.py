"""Unified optimisation registry, capability gate, and effectiveness check.

Every optimisation produced by any of the 16 research boards registers here.
The registry answers four questions at startup, and one at shutdown:

  startup  1. is this feature applicable to the hardware we are on?
           2. has it been accepted on this hardware?
           3. therefore: enable, or disable and say why?
  runtime  4. was the optimised path actually entered, or only the flag set?
  shutdown  5. which accepted features ended up disabled (regression signal)?

Design rules
------------
* A feature is never left "experimental + default off" forever.  Once
  ``status == HW_VERIFIED`` and the per-arch acceptance record is complete,
  ``resolve()`` promotes it to AUTO on that arch without anyone editing a
  launch parameter.  Leaving it off after that point raises a warning that is
  also picked up by the regression test.
* Disabling is always a decision with a reason string, never a silent skip.
* ``default_policy`` is the *starting* policy.  HW acceptance overrides it.
* No dependency on torch or vLLM: this module must import and self-test on a
  CPU-only login node.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------- vocabulary

EXPERIMENTAL = "EXPERIMENTAL"      # implemented, not measured end to end
BENCH_VERIFIED = "BENCH_VERIFIED"  # micro-benchmark measured, numbers recorded
HW_VERIFIED = "HW_VERIFIED"        # passed correctness + perf + stability on target HW
REJECTED = "REJECTED"              # measured, no gain, or unsafe: do not ship
STATUSES = (EXPERIMENTAL, BENCH_VERIFIED, HW_VERIFIED, REJECTED)

POLICY_OFF = "OFF"
POLICY_AUTO = "AUTO"
POLICY_ON = "ON"
POLICIES = (POLICY_OFF, POLICY_AUTO, POLICY_ON)


@dataclass(frozen=True)
class Capability:
    """What the current process is actually running on."""
    arch: str
    warp_size: int
    cu: int
    dtk: str = ""
    dtype: str = "fp16"
    tp: int = 1
    device_count: int = 1

    def as_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- feature

@dataclass
class OptFeature:
    fid: str                       # stable id, e.g. "b01.gemv_dispatch"
    board: str                     # A01..D02
    name: str
    impl: str                      # module path or source file
    hw: Tuple[str, ...]            # arches where this may run
    status: str
    correctness: str               # "exact", "maxAbsErr=5.96e-08", ...
    speedup: str                   # measured, with the baseline named
    preconditions: Tuple[str, ...] = ()   # e.g. ("dtype=fp16", "tp<=2")
    default_policy: str = POLICY_OFF
    fallback: str = ""             # what runs when disabled
    acceptance: Dict[str, dict] = field(default_factory=dict)  # arch -> record
    bench_arch: str = "gfx906"     # where speedup/correctness were measured
    notes: str = ""

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"{self.fid}: bad status {self.status}")
        if self.default_policy not in POLICIES:
            raise ValueError(f"{self.fid}: bad policy {self.default_policy}")

    def accepted_on(self, arch: str) -> bool:
        rec = self.acceptance.get(arch)
        if not rec:
            return False
        return bool(rec.get("correct")) and bool(rec.get("stable")) and rec.get("perf_ok")


@dataclass
class Resolution:
    fid: str
    enabled: bool
    backend: str
    reason: str
    status: str
    accepted: bool
    warned: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- registry

class Registry:
    def __init__(self) -> None:
        self._f: Dict[str, OptFeature] = {}
        self._calls: Dict[str, int] = {}
        self._resolved: Dict[str, Resolution] = {}
        self._cap: Optional[Capability] = None
        self._boot_ts = time.time()
        self.warnings: List[str] = []

    # -- registration ------------------------------------------------------
    def register(self, f: OptFeature) -> OptFeature:
        if f.fid in self._f:
            raise KeyError(f"duplicate feature id {f.fid}")
        self._f[f.fid] = f
        self._calls[f.fid] = 0
        return f

    def get(self, fid: str) -> OptFeature:
        return self._f[fid]

    def all(self) -> List[OptFeature]:
        return list(self._f.values())

    # -- capability detection ---------------------------------------------
    @staticmethod
    def detect() -> Capability:
        """Best-effort probe.  Never raises; returns an UNKNOWN arch instead."""
        arch, cu, ws, dtk = "UNKNOWN", 0, 64, ""
        try:
            import subprocess
            out = subprocess.run(["hy-smi", "--showproductname"], capture_output=True,
                                 text=True, timeout=5).stdout
            if "gfx936" in out or "BW1000" in out:
                arch = "gfx936"
            elif "gfx906" in out:
                arch = "gfx906"
        except Exception:
            pass
        try:
            if arch == "UNKNOWN" and os.path.exists("/opt/dtk-26.10"):
                arch = "gfx906"
        except Exception:
            pass
        dtk = os.environ.get("DTK_VERSION", "")
        try:
            ws = int(os.environ.get("DCU_WARP_SIZE", "64"))
        except Exception:
            ws = 64
        return Capability(arch=arch, warp_size=ws, cu=cu, dtk=dtk)

    # -- resolution --------------------------------------------------------
    def resolve(self, cap: Capability) -> Dict[str, Resolution]:
        self._cap = cap
        self.warnings = []
        out: Dict[str, Resolution] = {}
        for f in self._f.values():
            accepted = f.accepted_on(cap.arch)
            enabled, backend, reason, warned = False, "", "", False

            if f.status == REJECTED:
                reason = f"measured no gain or unsafe: {f.notes or f.speedup}"
            elif cap.arch not in f.hw:
                reason = f"arch {cap.arch} not in supported set {f.hw}"
            elif not self._preconditions_ok(f, cap):
                reason = self._precondition_reason(f, cap)
            elif not accepted and f.status == HW_VERIFIED:
                reason = f"HW_VERIFIED but acceptance record for {cap.arch} is incomplete"
            elif accepted:
                # acceptance on this arch always wins over a stale OFF default
                enabled = True
                backend = f.impl
                if f.default_policy == POLICY_OFF:
                    reason = "auto-promoted: HW acceptance complete on this arch"
                else:
                    reason = f"accepted on {cap.arch}, policy {f.default_policy}"
            elif f.default_policy == POLICY_ON:
                enabled = True
                backend = f.impl
                reason = "policy ON (not yet HW accepted: opt-in only)"
            elif (f.default_policy == POLICY_AUTO and f.status == BENCH_VERIFIED
                  and cap.arch == f.bench_arch):
                enabled = True
                backend = f.impl
                reason = "policy AUTO, bench verified on this arch, awaiting HW acceptance"
            elif (f.default_policy == POLICY_AUTO and f.status == BENCH_VERIFIED
                  and cap.arch != f.bench_arch):
                reason = (f"bench numbers are from {f.bench_arch}; {cap.arch} has no acceptance "
                          f"record, so this stays off until verified on {cap.arch}")
            else:
                reason = f"policy {f.default_policy}, status {f.status}"

            # a feature that passed acceptance but is off is a regression signal
            if accepted and not enabled:
                warned = True
                self.warnings.append(
                    f"{f.fid}: accepted on {cap.arch} yet disabled ({reason})")

            r = Resolution(fid=f.fid, enabled=enabled,
                           backend=backend if enabled else (f.fallback or "baseline"),
                           reason=reason, status=f.status, accepted=accepted, warned=warned)
            out[f.fid] = r
        self._resolved = out
        return out

    @staticmethod
    def _preconditions_ok(f: OptFeature, cap: Capability) -> bool:
        for p in f.preconditions:
            if not Registry._check_one(p, cap):
                return False
        return True

    @staticmethod
    def _precondition_reason(f: OptFeature, cap: Capability) -> str:
        bad = [p for p in f.preconditions if not Registry._check_one(p, cap)]
        return "precondition not met: " + ", ".join(bad)

    @staticmethod
    def _check_one(p: str, cap: Capability) -> bool:
        p = p.strip()
        if p.startswith("dtype="):
            return cap.dtype == p.split("=", 1)[1]
        if p.startswith("tp<="):
            return cap.tp <= int(p.split("<=", 1)[1])
        if p.startswith("tp=="):
            return cap.tp == int(p.split("==", 1)[1])
        if p.startswith("warp_size=="):
            return cap.warp_size == int(p.split("==", 1)[1])
        if p.startswith("cu>="):
            return cap.cu >= int(p.split(">=", 1)[1])
        if p.startswith("arch="):
            return cap.arch == p.split("=", 1)[1]
        # unknown predicate: fail closed, and say so through the reason string
        return False

    # -- runtime tracking --------------------------------------------------
    def note_call(self, fid: str, n: int = 1) -> None:
        if fid not in self._calls:
            raise KeyError(f"unregistered feature {fid}")
        self._calls[fid] += n

    def calls(self, fid: str) -> int:
        return self._calls.get(fid, 0)

    def assert_effective(self, fids: Optional[List[str]] = None) -> List[str]:
        """Config flags are not proof.  A feature counts as live only if the
        optimised path was actually entered at least once."""
        bad = []
        for fid in (fids or list(self._resolved)):
            r = self._resolved.get(fid)
            if r is None:
                bad.append(f"{fid}: not resolved")
            elif r.enabled and self.calls(fid) == 0:
                bad.append(f"{fid}: enabled via {r.backend} but never called")
        return bad

    # -- reporting ---------------------------------------------------------
    def boot_log(self) -> str:
        cap = self._cap
        lines = [f"[opt] capability arch={cap.arch} warpSize={cap.warp_size} "
                 f"cu={cap.cu} dtype={cap.dtype} tp={cap.tp} dtk={cap.dtk or '?'}"]
        on = [r for r in self._resolved.values() if r.enabled]
        lines.append(f"[opt] enabled {len(on)}/{len(self._resolved)}")
        for r in sorted(self._resolved.values(), key=lambda x: x.fid):
            mark = "ON " if r.enabled else "off"
            lines.append(f"[opt] {mark} {r.fid:<28} {r.status:<15} "
                         f"backend={r.backend:<24} {r.reason}")
        for w in self.warnings:
            lines.append(f"[opt][WARN] {w}")
        return "\n".join(lines)

    def status_dict(self) -> dict:
        return {
            "arch": self._cap.arch if self._cap else "UNKNOWN",
            "boot_ts": self._boot_ts,
            "features": [
                dict(fid=f.fid, board=f.board, name=f.name, status=f.status,
                     policy=f.default_policy, accepted=f.accepted_on(self._cap.arch) if self._cap else False,
                     enabled=self._resolved[f.fid].enabled if f.fid in self._resolved else False,
                     backend=self._resolved[f.fid].backend if f.fid in self._resolved else "",
                     reason=self._resolved[f.fid].reason if f.fid in self._resolved else "",
                     calls=self.calls(f.fid),
                     effective=(self._resolved[f.fid].enabled and self.calls(f.fid) > 0)
                     if f.fid in self._resolved else False,
                     fallback=f.fallback, correctness=f.correctness, speedup=f.speedup)
                for f in self._f.values()
            ],
            "warnings": self.warnings,
        }

    def dump(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump(self.status_dict(), fh, indent=2)


# ---------------------------------------------------------------- the shipped set

def build_default_registry() -> Registry:
    """Every optimisation this project has produced, one row each.

    speedup strings name their baseline on purpose: a number without a named
    baseline is not a result, it is a number.
    """
    r = Registry()

    r.register(OptFeature(
        fid="b01.gemv_dispatch", board="B01", name="FP16 GEMV dispatch",
        impl="ops.gfx906.gemv.gemv_dispatch", hw=("gfx906", "gfx936"),
        status=BENCH_VERIFIED,
        correctness="maxAbsErr 6.8e-07 over 15 real shapes",
        speedup="2.9577 ms vs hipblasGemmEx(m=1) 26.8232 ms = 9.07x (gfx906)",
        preconditions=("dtype=fp16",),
        default_policy=POLICY_AUTO,
        fallback="hipblasGemmEx",
        acceptance={"gfx936": {"correct": False, "stable": False, "perf_ok": False,
                               "note": "gfx936 hardware run not performed"}},
        notes="baseline is the generic hipBLAS m=1 path, NOT the production Triton kernel"))

    r.register(OptFeature(
        fid="b03.router_v2", board="B03", name="MoE router (vectorised dot + warp top-k)",
        impl="ops.gfx906.diag.router_v2", hw=("gfx906", "gfx936"),
        status=BENCH_VERIFIED,
        correctness="fp32 FMA path: maxAbsErr 1.99e-06 on random, 4.21e-06 on near-equal logits, "
                    "top-8 exact in all four boundary cases",
        speedup="dot 8.00 us (fp32) + top-8 14.33 us = ~22 us vs 260.6 us = 11.9x (gfx906)",
        preconditions=("dtype=fp16",),
        default_policy=POLICY_AUTO,
        fallback="fp32 dot + serial top-8",
        acceptance={"gfx936": {"correct": False, "stable": False, "perf_ok": False}},
        notes="fp32 accumulation is NOT slower than half2 (8.00 vs 8.03 us): the bottleneck is "
              "weight bytes, not multiplies, so the half2 trade bought nothing"))

    r.register(OptFeature(
        fid="b04.moe_grouped", board="B04", name="Grouped expert gate_up/down",
        impl="ops.gfx906.moe.moe_grouped", hw=("gfx906", "gfx936"),
        status=BENCH_VERIFIED,
        correctness="fused vs per-expert launch, elementwise diff 0",
        speedup="gate_up M=1 105.1->51.1 us (2.06x), down 124.7->32.8 us (3.80x) (gfx906)",
        preconditions=("dtype=fp16",),
        default_policy=POLICY_AUTO, fallback="per-expert launch",
        acceptance={"gfx936": {"correct": False, "stable": False, "perf_ok": False}}))

    r.register(OptFeature(
        fid="b04.mlp_full_fusion", board="B04", name="Fully fused expert MLP",
        impl="ops.gfx906.moe.moe_mlp.B_fused_lds_1cta", hw=("gfx906", "gfx936"),
        status=REJECTED,
        correctness="maxAbsErr 9.7e-04 (correct)",
        speedup="3160.7 us vs 1958.4 us two-stage = 1.61x SLOWER (gfx906)",
        default_policy=POLICY_OFF, fallback="two-stage launch",
        notes="one CTA per expert collapses occupancy; 2 KiB intermediate already in L2"))

    r.register(OptFeature(
        fid="b05.gdn_decode_v2", board="B05", name="GDN recurrent decode (warp-coalesced)",
        impl="ops.gfx906.gdn.gdn_ops.v2_warp_coalesced", hw=("gfx906", "gfx936"),
        status=BENCH_VERIFIED,
        correctness="maxAbsErr 5.96e-08",
        speedup="53.8 us vs 664.1 us = 12.3x, 78.9 GB/s (gfx906)",
        preconditions=("dtype=fp16",),
        default_policy=POLICY_AUTO, fallback="column-block reference kernel",
        acceptance={"gfx936": {"correct": False, "stable": False, "perf_ok": False}}))

    r.register(OptFeature(
        fid="b06.qsa_indexer_v2", board="B06", name="QSA indexer, 4 blocks per CTA",
        impl="ops.gfx906.qsa.qsa_ops.v2_four_blocks_cta", hw=("gfx906", "gfx936"),
        status=BENCH_VERIFIED,
        correctness="maxAbsErr 4.8e-07",
        speedup="462.3 us vs 803.3 us at T=32/B=8192 = 1.74x, 584 GFLOP/s; but v1 wins below "
                "B=2048 (5.6 vs 8.6 us at T=1/B=512) - dispatch on B, not unconditional",
        preconditions=("dtype=fp16",),
        default_policy=POLICY_AUTO, fallback="one warp per block",
        acceptance={"gfx936": {"correct": False, "stable": False, "perf_ok": False}}))

    r.register(OptFeature(
        fid="b06.qsa_sparse_v4", board="B06", name="QSA sparse attention split-K4 (wave64)",
        impl="ops.gfx906.qsa.attn64.v4_wave64_splitK4", hw=("gfx906", "gfx936"),
        status=BENCH_VERIFIED,
        correctness="maxAbsErr 7.5e-06 at T=32/TOPK=512",
        speedup="192.8 us vs 711.1 us = 3.69x over single pass; 1.4-1.6 GB/s (gfx906)",
        preconditions=("dtype=fp16", "warp_size==64"),
        default_policy=POLICY_OFF, fallback="single-pass wave kernel",
        acceptance={"gfx936": {"correct": False, "stable": False, "perf_ok": False}},
        notes="structural ceiling: one full-wave reduction per key"))

    r.register(OptFeature(
        fid="c02.ngram_wave_row", board="C02", name="n-gram lookup, wavefront per row",
        impl="ops.gfx906.ple.ple_mtp.gather_v2", hw=("gfx906", "gfx936"),
        status=BENCH_VERIFIED,
        correctness="bit-exact copy",
        speedup="6.38 us vs 87.20 us at N=512 = 13.7x, 12.5 ns/row (gfx906)",
        default_policy=POLICY_AUTO, fallback="thread per row",
        acceptance={"gfx936": {"correct": False, "stable": False, "perf_ok": False}}))

    r.register(OptFeature(
        fid="c02.ple_gate_conv_fused", board="C02", name="PLE gate x conv + residual, one launch",
        impl="ops.gfx906.ple.ple_mtp.ple_fused", hw=("gfx906", "gfx936"),
        status=BENCH_VERIFIED,
        correctness="maxAbsErr 2.44e-04 (fp16 out)",
        speedup="59.34 us vs 88.68 us at T=256 = 1.49x, 353 GB/s (gfx906)",
        preconditions=("dtype=fp16",),
        default_policy=POLICY_AUTO, fallback="conv then gate, two launches",
        acceptance={"gfx936": {"correct": False, "stable": False, "perf_ok": False}}))

    r.register(OptFeature(
        fid="c04.mtp_fc_fused", board="C04", name="MTP fc_embedding, row-vec fused",
        impl="ops.gfx906.mtp.fc_rows.fc2_row", hw=("gfx906", "gfx936"),
        status=BENCH_VERIFIED,
        correctness="maxAbsErr 1.66e-03",
        speedup="29.98 us vs 620.07 us = 20.7x, 560 GB/s (gfx906)",
        preconditions=("dtype=fp16",),
        default_policy=POLICY_AUTO, fallback="two separate GEMV launches",
        acceptance={"gfx936": {"correct": False, "stable": False, "perf_ok": False}}))

    r.register(OptFeature(
        fid="c03.graph_capture", board="C03", name="CUDA/HIP graph capture of the op chain",
        impl="ops.gfx906.fuse.fuse_ops.graph_chain8", hw=("gfx906", "gfx936"),
        status=REJECTED,
        correctness="bit-exact replay",
        speedup="137.5 us vs 141.2 us = 1.027x, below noise (gfx906)",
        default_policy=POLICY_OFF, fallback="direct launches",
        notes="chain kernels are ~30 us each; launch cost is not the bottleneck"))

    r.register(OptFeature(
        fid="c04.mtp_ssm_slots", board="C04", name="GDN SSM slot-addressed state (spec rollback)",
        impl="ops.gfx906.mtp.spec_ops.ssm_slot", hw=("gfx906", "gfx936"),
        status=BENCH_VERIFIED,
        correctness="slot write and in-place write produce identical state at K=1 (98.0 vs 98.0 us); rollback is a slot index assignment, 0 bytes copied",
        speedup="K=4 window: 471.6 us distinct slots vs 386.8 us in place = 22% slower, cause is 8 MiB working set leaving L2; extra memory 300 MiB at 30 layers",
        preconditions=("dtype=fp16",),
        default_policy=POLICY_OFF, fallback="in-place state + full snapshot before draft",
        acceptance={"gfx936": {"correct": False, "stable": False, "perf_ok": False}}))


    r.register(OptFeature(
        fid="c04.mtp_verify_gemv", board="C04", name="multi-token verify over lm_head, X in VGPR",
        impl="ops.gfx906.mtp.verify_multi.v_regx", hw=("gfx906", "gfx936"),
        status=BENCH_VERIFIED,
        correctness="top-1 argmax 8/8 at K=8, 4/4 at K=4, 2/2 at K=2 against an fp64 reference; "
                    "maxAbsErr 7.7e-03 from fp16 accumulation, fp32 across-lane reduction",
        speedup="K=4 1.689 ms vs 5.386 ms per-token = 3.19x; K=8 3.534 ms vs 10.941 ms = 3.10x; "
                "K=2 1.555 ms = 2.70x; K=1 keeps the per-token kernel (1.379 vs 3.349 ms)",
        preconditions=("dtype=fp16",),
        default_policy=POLICY_AUTO, fallback="per-token lm_head GEMV, one row per CTA",
        notes="scratch=0 confirmed via hipFuncGetAttributes; Q=8 pushes 181 VGPR and loses 39%, "
              "so K=8 runs as two batches of 4. Breakeven needs nacc>=3 of 8 (37.5% acceptance). "
              "Not wired into vLLM yet: no python dispatch layer exists for note_call."))

    r.register(OptFeature(
        fid="c04.mtp_reject_fused", board="C04", name="greedy rejection sampling, fused ballot",
        impl="ops.gfx906.mtp.spec_ops.reject_greedy_fused", hw=("gfx906", "gfx936"),
        status=REJECTED,
        correctness="nacc matches expectation for K=1/4/8 (1/2/2)",
        speedup="5.76 us vs 3.94 us split at K=8 = slower; both are launch-bound",
        default_policy=POLICY_OFF, fallback="host-side or verify epilogue",
        notes="do not launch separately; fold into the verify epilogue instead"))


    r.register(OptFeature(
        fid="b03.router_half2", board="B03", name="router dot with __hmul2",
        impl="ops.gfx906.diag.router_fp32.dot_half2", hw=("gfx906", "gfx936"),
        status=REJECTED,
        correctness="near-equal logits: top-8 wrong 7 of 8; extreme input maxAbsErr 8.37e-02",
        speedup="8.03 us vs fp32 8.00 us: same speed, three orders worse precision",
        default_policy=POLICY_OFF, fallback="fp32 FMA dot",
        notes="routing collapses on near-ties; not a precision/latency trade since it saves no bytes"))

    r.register(OptFeature(
        fid="c04.mtp_verify_tile", board="C04", name="MTP verify, output-row tiling with X resident",
        impl="ops.gfx906.mtp.verify_tile (not written yet)", hw=("gfx906", "gfx936"),
        status=EXPERIMENTAL,
        correctness="not implemented",
        speedup="target: K=8 at 3x or better. Row-per-CTA repeats X N times (7.9 GB at K=8), "
                "templating K alone made it worse: 55243 us vs 10544 us",
        preconditions=("dtype=fp16",),
        default_policy=POLICY_OFF, fallback="per-token lm_head GEMV",
        notes="MTP gate. Do not wire MTP until this clears 3x."))


    r.register(OptFeature(
        fid="b05.gdn_decode_v3", board="B05", name="GDN decode, column blocks split across 4 CTAs",
        impl="ops.gfx906.gdn.gdn_ops.gdn_decode_v3<4>", hw=("gfx906", "gfx936"),
        status=BENCH_VERIFIED,
        correctness="maxAbsErr 8.94e-08 vs fp32 reference; same value as v2 within reduction order",
        speedup="29.9 us vs 53.8 us v2 = 1.80x, 142.1 GB/s vs 78.9 (gfx906, D=128, Hv=32)",
        preconditions=("dtype=fp16",),
        default_policy=POLICY_AUTO, fallback="gdn_decode_v2, one CTA per value head",
        notes="grid Hv*4 with blockDim 128; lkv capacity guard returns early if blockDim implies "
              "more than 8 warps. 32 CTAs left half the CUs idle, which was the whole gap."))

    r.register(OptFeature(
        fid="b05.gdn_conv1d_v1", board="B05", name="GDN conv1d prefill, one CTA per token",
        impl="ops.gfx906.gdn.gdn_ops.conv1d_prefill_v1", hw=("gfx906", "gfx936"),
        status=BENCH_VERIFIED,
        correctness="maxAbsErr 4.88e-04 (fp16 accumulate)",
        speedup="66.0 GB/s at T=1024; weight-resident v2 is 2x slower above T=64 and vec8 v3 is "
                "not competitive",
        preconditions=("dtype=fp16",),
        default_policy=POLICY_AUTO, fallback="torch conv1d",
        notes="66 GB/s is a layout ceiling: the t-1..t-3 history is read as scalars across 16 KiB. "
              "The real fix is upstream writing in_proj_qkv channel-major, not this kernel."))

    # --- Third-party BoltOPs backend (dispatch wiring only; default OFF) ---
    # Two registry gates mirror the operator groups in
    # runtime/q4runtime/boltops_dispatch.py. They are NOT measured in this repo:
    # status stays EXPERIMENTAL, default OFF, and the boltops module is neither
    # imported nor active unless BOTH the registry resolves ON and
    # Q4_MOE_BACKEND=boltops is set explicitly.
    r.register(OptFeature(
        fid="b01.boltops_moe", board="B01",
        name="BoltOPs fused MoE experts (third-party backend)",
        impl="boltops.fused_experts", hw=("gfx936",),
        status=EXPERIMENTAL,
        correctness="N/A: wiring only; no end-to-end numeric correctness run in this repo",
        speedup="N/A: this task wires dispatch only. BoltOPs MoE numbers are upstream "
                "third_party/boltops/docs/ops/fused_moe/performance_report.md "
                "(上游实测, 非本仓真机)",
        preconditions=("arch=gfx936",),
        default_policy=POLICY_OFF,
        fallback="original vllm_fl fused_experts Triton / FlagGems path",
        acceptance={},
        notes="Gate: active only when registry resolves ON AND Q4_MOE_BACKEND=boltops. "
              "EXPERIMENTAL: not HW-verified in this repo; default off; fail closed on unknown env."))

    r.register(OptFeature(
        fid="b01.boltops_gdn", board="B01",
        name="BoltOPs GDN recurrent kernels, four ops (third-party backend)",
        impl="boltops.fla.gdn.{fused_recurrent_gated_delta_rule_packed_decode,"
             "chunk_fwd_o,recompute_w_u_fwd,gdn_qkvzba_split}",
        hw=("gfx936",),
        status=EXPERIMENTAL,
        correctness="N/A: wiring only; no end-to-end numeric correctness run in this repo",
        speedup="N/A: wiring only. BoltOPs GDN numbers are upstream "
                "third_party/boltops/docs/ops/fla/gdn.md (上游实测, 非本仓真机)",
        preconditions=("arch=gfx936",),
        default_policy=POLICY_OFF,
        fallback="original vllm_fl GDN Triton / FlagGems path",
        acceptance={},
        notes="Groups the four Qwen4 GDN ops under one registry gate; the same env + "
              "registry rules apply as b01.boltops_moe."))

    return r


# ---------------------------------------------------------------- self-test

if __name__ == "__main__":
    r = build_default_registry()
    for arch in ("gfx906", "gfx936"):
        cap = Capability(arch=arch, warp_size=64, cu=64, dtk="26.10")
        r.resolve(cap)
        print(r.boot_log())
        print(f"[opt] arch={arch} warnings={len(r.warnings)}")
        print("-" * 70)
    bad = r.assert_effective()
    print(f"[opt] ineffective enabled features: {bad}")
