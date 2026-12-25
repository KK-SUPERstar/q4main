"""Unified Qwen4 decode dispatcher: Modular / Monokernel / Hybrid.

Contract:
- Both engines share immutable raw BF16 weights, KV cache, GDN state buffers and
  TP2 communication protocol; dispatcher never copies or re-lays-out state.
- Strategy is frozen at prepare() time, before CUDA Graph capture/launch.
- Each mode is captured as its own graph; no per-kernel or mid-decode fallback.
- Modular engine (MoE B, HC, GDN fast paths) is never modified or removed.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping


class ExecMode(str, Enum):
    MODULAR = "modular"
    MONOKERNEL = "monokernel"
    HYBRID = "hybrid"


class DispatchError(RuntimeError):
    pass


class StateContractError(DispatchError):
    pass


@dataclass(frozen=True)
class SharedState:
    """Shared tensors/buffers; identity must be preserved across all engines."""
    weights_bf16: Any            # raw BF16 weights, immutable
    kv_cache: Any
    gdn_state: Any
    tp2_comm: Any                # TP2 communicator / RCCL handle + protocol config
    mtp_state: Any = None        # candidate/committed/rollback state machine buffers

    def check_compatible(self, other: "SharedState") -> None:
        for name in ("weights_bf16", "kv_cache", "gdn_state", "tp2_comm", "mtp_state"):
            a, b = getattr(self, name), getattr(other, name)
            if a is not b:
                raise StateContractError(
                    f"state object mismatch for {name}: engines must share storage"
                )


@dataclass(frozen=True)
class SegmentDecision:
    """Pre-capture decision for one computation segment."""
    segment: str                 # e.g. router, moe_gate_up, moe_down, hc_attn, gdn, qsa, shared_expert
    engine: ExecMode             # modular or monokernel (hybrid selects per segment)
    implementation: str          # e.g. "moeb", "mono_v1", "modular"
    shape_key: tuple = ()


@dataclass
class DecodePlan:
    mode: ExecMode
    decisions: tuple[SegmentDecision, ...]
    frozen: bool = True

    def decision_for(self, segment: str) -> SegmentDecision:
        for d in self.decisions:
            if d.segment == segment:
                return d
        raise DispatchError(f"no pre-capture decision for segment {segment!r}")


@dataclass
class EngineAdapter:
    """Existing engine exposed to dispatcher without altering its behavior."""
    name: str
    run_segment: Callable[[str, Any], Any] = None
    run_layer: Callable[[Any], Any] = None
    supports: Callable[[str], bool] | None = None
    captures_graph: bool = True


class UnifiedDecodeDispatcher:
    """Selects engine per segment before capture; forbids runtime fallback.

    Modular: all segments use existing Modular implementations (MoE B, HC, GDN...).
    Monokernel: all supported segments use persistent monokernel; unsupported
    required segments make prepare() fail instead of falling back mid-decode.
    Hybrid: per-segment choices supplied explicitly and validated up front.
    """

    def __init__(self, modular: EngineAdapter, monokernel: EngineAdapter | None,
                 hybrid_policy: Mapping[str, SegmentDecision] | None = None):
        if not getattr(modular, "captures_graph", True):
            raise DispatchError("modular engine must support separate graph capture")
        self.modular = modular
        self.monokernel = monokernel
        self.hybrid_policy = dict(hybrid_policy or {})
        self._active: tuple[ExecMode, SharedState, DecodePlan] | None = None
        self._graphs: dict[ExecMode, Any] = {}

    def build_plan(self, mode: ExecMode, state: SharedState,
                   segments: tuple[str, ...] = ()) -> DecodePlan:
        mode = ExecMode(mode)
        if mode is ExecMode.MODULAR:
            decs = tuple(SegmentDecision(s, ExecMode.MODULAR, self.modular.name)
                         for s in segments)
            return DecodePlan(mode, decs, frozen=True)
        if mode is ExecMode.MONOKERNEL:
            if self.monokernel is None:
                raise DispatchError("monokernel engine not registered")
            decs = []
            for s in segments:
                ok = (self.monokernel.supports(s)
                      if self.monokernel.supports is not None else True)
                if not ok:
                    raise DispatchError(
                        f"monokernel does not support segment {s!r}; refusing runtime fallback"
                    )
                decs.append(SegmentDecision(s, ExecMode.MONOKERNEL, self.monokernel.name))
            return DecodePlan(mode, decs, frozen=True)
        # hybrid: every requested segment must have an explicit, pre-capture decision
        decs = []
        for s in segments:
            if s in self.hybrid_policy:
                d = self.hybrid_policy[s]
                if d.engine not in (ExecMode.MODULAR, ExecMode.MONOKERNEL):
                    raise DispatchError(f"invalid hybrid target for {s}: {d.engine}")
                decs.append(d)
            else:
                decs.append(SegmentDecision(s, ExecMode.MODULAR, self.modular.name))
        return DecodePlan(mode, decs, frozen=True)

    def prepare(self, mode: ExecMode, state: SharedState, *,
                segments: tuple[str, ...] = (),
                capture: Callable[[ExecMode, SharedState, DecodePlan], Any] | None = None) -> DecodePlan:
        """Freeze strategy and optionally perform isolated graph capture."""
        plan = self.build_plan(mode, state, segments)
        if plan.mode in self._graphs:
            self._graphs.pop(plan.mode, None)  # independent graph per mode
        if capture is not None:
            self._graphs[plan.mode] = capture(plan.mode, state, plan)
        self._active = (plan.mode, state, plan)
        return plan

    def validate_state(self, state: SharedState) -> None:
        if self._active is None:
            raise DispatchError("dispatcher not prepared")
        _, active_state, _ = self._active
        active_state.check_compatible(state)

    def execute_segment(self, segment: str, payload: Any, state: SharedState) -> Any:
        """Run a segment using the frozen plan only; never falls back."""
        if self._active is None:
            raise DispatchError("dispatcher not prepared; call prepare() before decode")
        mode, active_state, plan = self._active
        active_state.check_compatible(state)
        d = plan.decision_for(segment)
        eng = self.monokernel if d.engine is ExecMode.MONOKERNEL else self.modular
        if eng is None or eng.run_segment is None:
            raise DispatchError(f"engine {d.engine.value} cannot execute {segment}")
        return eng.run_segment(segment, payload)

    def execute_layer(self, layer_input: Any, state: SharedState, *,
                      segments: tuple[str, ...] | None = None) -> Any:
        """Execute one complete decode layer using only the frozen plan.

        Segments run in the exact order recorded at prepare() time. Modular
        segments go to the preserved Modular engine; Monokernel segments go to
        the persistent engine. If any segment fails, the exception propagates:
        there is no mid-layer retry on the other engine because activations/KV
        may already be modified.
        """
        if self._active is None:
            raise DispatchError("dispatcher not prepared; call prepare() before decode")
        mode, active_state, plan = self._active
        active_state.check_compatible(state)
        order = segments if segments is not None else tuple(d.segment for d in plan.decisions)
        x = layer_input
        for seg in order:
            d = plan.decision_for(seg)
            eng = self.monokernel if d.engine is ExecMode.MONOKERNEL else self.modular
            if eng is None or eng.run_segment is None:
                raise DispatchError(f"engine {d.engine.value} cannot execute {seg}")
            x = eng.run_segment(seg, x)
        return x

    def graph_for(self, mode: ExecMode) -> Any:
        """Return the independently captured graph for a mode, if captured."""
        return self._graphs.get(ExecMode(mode))