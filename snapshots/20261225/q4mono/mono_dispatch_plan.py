"""Bind the 40-layer ExecutionPlan to UnifiedDecodeDispatcher (CPU tested).

Modes:
- MODULAR: every segment routed to the preserved production Modular engine.
- MONOKERNEL: every segment must have a monokernel implementation whose status
  is at least PROVEN_MICROBENCH; any PENDING_GPU segment makes prepare() fail
  with the exact missing list.  This prevents a QSA/Shared-Expert gap from
  silently falling back to Modular at decode time.
- HYBRID: explicit segment->engine policy, validated before capture.  Unlisted
  segments stay Modular unless strict=True (then they must be listed).

Device status is recorded on SegmentSpec.status; only GPU runs can promote a
segment to PROVEN_CUDA_GRAPH.  CPU tests verify routing/order/graph isolation.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping, Callable
from decode_dispatcher import (DecodePlan, DispatchError, EngineAdapter, ExecMode, SegmentDecision, SharedState, UnifiedDecodeDispatcher)
from mono_plan import (ExecutionPlan, Segment, SegmentSpec, SupportLevel,
    build_execution_plan, persistent_buffers)

# Segment -> monokernel implementation name for segments that have a device
# path at all.  Status still decides whether MONOKERNEL mode can be prepared.
MONO_IMPL: dict[Segment, str] = {
    Segment.HC_NORM: "hc_seg.inc/combine_norm",
    Segment.HC_DOWN: "hc_seg.inc/down_silu_inject",
    Segment.HC_UP_GATE_MIX: "hc_seg.inc/up_gate_mix",
    Segment.GDN: "mono_gdn_layer.hip/GDN(pre-RCCL)",
    Segment.QSA: "qsa_prepare.hip + qsa_indexer.hip + qsa_core_tail.hip",
    Segment.ATTN_OUT: "local partial + TP2 RCCL allreduce (2-GPU verified)",
    Segment.HC_ATTN_MIX: "hc_seg.inc/combine_norm",
    Segment.MOE_ROUTER: "moe_seg2.chain.inc/router",
    Segment.MOE_EXPERTS: "moe_seg2.chain.inc/routed",
    Segment.SHARED_EXPERT: "moe_seg2.chain.inc/shared_expert",
    Segment.HC_MLP_MIX: "hc_seg.inc/combine_norm",
}

_READY = {SupportLevel.PROVEN_CUDA_GRAPH, SupportLevel.PROVEN_MICROBENCH}


@dataclass(frozen=True)
class Readiness:
    segment: Segment
    status: SupportLevel
    mono_impl: str


def readiness_matrix(plan: ExecutionPlan | None = None) -> tuple[Readiness, ...]:
    plan = plan or build_execution_plan()
    out: dict[Segment, Readiness] = {}
    for layer in plan.layers + (plan.mtp_draft,):
        for s in layer.segments:
            out.setdefault(s.segment, Readiness(s.segment, s.status, MONO_IMPL[s.segment]))
    return tuple(out[s] for s in Segment if s in out)


def mono_ready(plan: ExecutionPlan | None = None) -> tuple[bool, tuple[Segment, ...]]:
    missing = tuple(r.segment for r in readiness_matrix(plan) if r.status not in _READY)
    return (not missing, missing)


def build_segment_policy(mode: ExecMode, plan: ExecutionPlan, *,
                         hybrid: Mapping[Segment, ExecMode] | None = None,
                         strict: bool = False) -> dict[Segment, tuple[ExecMode, str]]:
    """Freeze one (engine, implementation) decision per segment type."""
    mode = ExecMode(mode)
    hybrid = dict(hybrid or {})
    all_specs: dict[Segment, SegmentSpec] = {}
    for layer in plan.layers + (plan.mtp_draft,):
        for s in layer.segments:
            all_specs.setdefault(s.segment, s)
    policy: dict[Segment, tuple[ExecMode, str]] = {}
    for seg, spec in all_specs.items():
        if mode is ExecMode.MODULAR:
            policy[seg] = (ExecMode.MODULAR, spec.modular_impl)
        elif mode is ExecMode.MONOKERNEL:
            if spec.status not in _READY:
                raise DispatchError(
                    f"MONOKERNEL cannot prepare: segment {seg.value} is {spec.status.value}")
            policy[seg] = (ExecMode.MONOKERNEL, MONO_IMPL[seg])
        else:
            if seg in hybrid:
                eng = ExecMode(hybrid[seg])
                if eng not in (ExecMode.MODULAR, ExecMode.MONOKERNEL):
                    raise DispatchError(f"invalid hybrid target {eng} for {seg.value}")
                if eng is ExecMode.MONOKERNEL and spec.status not in _READY:
                    raise DispatchError(
                        f"HYBRID routes {seg.value} to MONOKERNEL but status={spec.status.value}")
                impl = MONO_IMPL[seg] if eng is ExecMode.MONOKERNEL else spec.modular_impl
                policy[seg] = (eng, impl)
            elif strict:
                raise DispatchError(f"strict HYBRID missing explicit policy for {seg.value}")
            else:
                policy[seg] = (ExecMode.MODULAR, spec.modular_impl)
    return policy


class PlannedLayerDispatcher(UnifiedDecodeDispatcher):
    """Concrete dispatcher extended with a 40-layer plan and segment policy."""

    def __init__(self, modular: EngineAdapter, monokernel: EngineAdapter | None,
                 plan: ExecutionPlan | None = None):
        self.plan = plan or build_execution_plan()
        hybrid = {
            seg.value: SegmentDecision(seg.value, eng, impl)
            for seg, (eng, impl) in build_segment_policy(
                ExecMode.HYBRID, self.plan).items()
        }
        super().__init__(modular, monokernel, hybrid)
        self.policy: dict[Segment, tuple[ExecMode, str]] = {}
        self.segment_count = 0

    def prepare_plan(self, mode: ExecMode, state: SharedState, *,
                     hybrid: Mapping[Segment, ExecMode] | None = None,
                     strict: bool = False,
                     capture: Callable | None = None) -> dict[Segment, tuple[ExecMode, str]]:
        self._require_state(state)
        policy = build_segment_policy(mode, self.plan, hybrid=hybrid, strict=strict)
        self.policy = policy
        self.hybrid_policy = {
            s.value: SegmentDecision(s.value, eng, impl) for s, (eng, impl) in policy.items()
        }
        # segment names in plan order; duplicate segment names are intentional:
        # every layer executes its own decision for that segment type.
        segs = tuple(s.value for l in self.plan.layers
                     for s in (x.segment for x in l.segments))
        self.segment_count = len(segs)
        self.prepare(mode, state, segments=segs, capture=capture)
        return policy

    def _require_state(self, state: SharedState) -> None:
        if state.weights_bf16 is None or state.kv_cache is None or state.gdn_state is None \
                or state.tp2_comm is None:
            raise DispatchError("shared state has missing required buffers")

    def execute_40_layers(self, hidden: Any, state: SharedState) -> Any:
        if not self.policy:
            raise DispatchError("prepare_plan() not called")
        x = hidden
        for layer in self.plan.layers:
            for spec in layer.segments:
                x = self.execute_segment(spec.segment.value, x, state)
        return x

    def execute_mtp_draft(self, hidden: Any, state: SharedState) -> Any:
        if not self.policy:
            raise DispatchError("prepare_plan() not called")
        x = hidden
        for spec in self.plan.mtp_draft.segments:
            x = self.execute_segment(spec.segment.value, x, state)
        return x

    def shared_buffer_specs(self):
        return persistent_buffers()
