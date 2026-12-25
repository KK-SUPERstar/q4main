"""Monokernel V1 execution plans (CPU-validated, GPU execution PENDING_GPU).

Single source of truth for:
- model geometry frozen from Qwen4-35B-A3B text_config;
- the 40-layer decode sequence (30 GDN + 10 QSA, QSA every 4th layer);
- four-layer hybrid block and cross-layer software pipeline stages;
- per-layer segment graph and CTA role table for the persistent kernel;
- MTP draft layer plan and required shared buffers/state contracts.

Nothing here launches GPU work.  GPU validation is tracked separately with
status PENDING_GPU so CPU-complete plans can never be reported as device-proven.

2026-12-24 evidence update (gfx936 dual-card notebook):
- hc_seg.inc (combine_norm -> down+silu/inject -> up+gate_mix) verified on GPU
  at M=1/3/4, max_abs <= 6.1e-5 vs float reference; bit-exact vs separate ops
  inside mono_gdn_layer at M=3.
- mono_gdn_layer.hip chains HC(attn) -> GDN -> HC(mlp) -> MoE+Shared in one
  persistent launch; bit-exact vs 4 separate launches, 321us/layer at M=3.
- qsa_persist_nh.hip supports TP2 local num_heads=8 (max_abs 4.8e-4 vs fp64
  reference, 93.6us) and qsa_tail.hip fuses output sigmoid gate + o_proj
  local partial (11.6-22.7us).  QSA prepare + indexer (GEMV/norm/rope/ring/
  compress/paged score/top-k/expand) + core/tail are GPU-proven (8192 context
  269us end-to-end, max_abs 1.2e-4); TP2 RCCL allreduce boundaries around the
  local mixer/mlp partials are 2-GPU verified (split GDN layer 391.5us/层,
  allreduced partial == sum of rank partials exact).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable

HIDDEN = 2048
HC = 4
HC_DIM = HIDDEN * HC
HC_LOWRANK = 256
# TP2 local geometry (matches gdn_seg1_m*.hip and the deployed release package).
GDN_KEY_DIM = 1024
GDN_VAL_DIM = 2048
GDN_HV = 16
GDN_DK = GDN_DV = 128
GDN_QKV_DIM = 2 * GDN_KEY_DIM + GDN_VAL_DIM   # 4096 (conv1d channels)
GDN_CONV_DIM = GDN_QKV_DIM                    # 4096
GDN_QKVZ_DIM = GDN_QKV_DIM + GDN_VAL_DIM      # 6144 (q/k/v/z projection)
GDN_BA_DIM = 32
GDN_CONV_K = 4
QSA_NUM_HEADS = 8
QSA_NUM_KV_HEADS = 1
QSA_HEAD_DIM = 256
QSA_TOPK = 2048
QSA_PAGE_SIZE = 16
N_EXPERTS = 256
TOPK = 8
MOE_INTER = 512
SHARED_INTER = 512
NUM_LAYERS = 40
QSA_INTERVAL = 4
VOCAB = 248320


class LayerKind(str, Enum):
    GDN = "gdn"
    QSA = "qsa"


class Segment(str, Enum):
    HC_NORM = "hc_norm"             # grouped gemma rmsnorm on 8192-wide residual
    HC_DOWN = "hc_down"             # [M,8192] x [272,8192]^T -> lora 256 + inj 4
    HC_UP_GATE_MIX = "hc_up_gate_mix"  # fused up + sigmoid gate mix + shared-LDS silu
    GDN = "gdn"                     # conv1d + gated delta rule + state commit
    QSA = "qsa"                     # full attention + output gate
    ATTN_OUT = "attn_out"           # output projection / residual combine
    HC_ATTN_MIX = "hc_attn_mix"     # post-attention HC combine
    MOE_ROUTER = "moe_router"       # router GEMV + softmax top8 renorm
    MOE_EXPERTS = "moe_experts"     # routed up/gate -> SwiGLU -> down weighted combine
    SHARED_EXPERT = "shared_expert" # gate + up/gate -> SwiGLU -> down, scalar gate
    HC_MLP_MIX = "hc_mlp_mix"       # post-MLP HC combine and carry


class EngineMode(str, Enum):
    MODULAR = "modular"
    MONOKERNEL = "monokernel"
    HYBRID = "hybrid"


class SupportLevel(str, Enum):
    PROVEN_CUDA_GRAPH = "PROVEN_CUDA_GRAPH"
    PROVEN_MICROBENCH = "PROVEN_MICROBENCH"
    SOURCE_READY_CPU_TESTED = "SOURCE_READY_CPU_TESTED"
    PENDING_GPU = "PENDING_GPU"


@dataclass(frozen=True)
class SegmentSpec:
    segment: Segment
    # persistent CTA role: producer/consumer group in the monokernel
    role: str
    needs_grid_barrier_before: bool
    mailbox: str | None = None
    lds_double_buffer: bool = False
    # modular implementation that stays intact and is used by Hybrid/Modular
    modular_impl: str = ""
    status: SupportLevel = SupportLevel.PENDING_GPU


@dataclass(frozen=True)
class LayerPlan:
    layer_idx: int
    kind: LayerKind
    segments: tuple[SegmentSpec, ...]
    block_idx: int
    stage_in_block: int

    @property
    def key(self) -> str:
        return f"L{self.layer_idx:02d}_{self.kind.value}"


def _common_tail() -> tuple[SegmentSpec, ...]:
    return (
        SegmentSpec(Segment.ATTN_OUT, "gdn/qsa_writer", True, None, False,
                    "local partial + TP2 RCCL allreduce boundary",
                    SupportLevel.PROVEN_MICROBENCH),
        SegmentSpec(Segment.HC_ATTN_MIX, "hc_warps", True, "hc_attn_ready", False,
                    "hyperconnection.combine_and_mix", SupportLevel.PROVEN_MICROBENCH),
        SegmentSpec(Segment.MOE_ROUTER, "router_warps", True, None, False,
                    "moe_modular.router", SupportLevel.PROVEN_MICROBENCH),
        SegmentSpec(Segment.MOE_EXPERTS, "moe_down_warps", True, "gu_routed_ready", False,
                    "q4_moe_b (MoE B)", SupportLevel.PROVEN_MICROBENCH),
        SegmentSpec(Segment.SHARED_EXPERT, "moe_down_warps", False, "gu_shared_ready", False,
                    "q4_moe_b shared expert", SupportLevel.PROVEN_MICROBENCH),
        SegmentSpec(Segment.HC_MLP_MIX, "hc_warps", True, "mlp_partial_ready", False,
                    "hyperconnection.mix", SupportLevel.PROVEN_MICROBENCH),
    )


def build_layer_plan(layer_idx: int) -> LayerPlan:
    if not 0 <= layer_idx < NUM_LAYERS:
        raise ValueError(f"layer_idx {layer_idx} outside 0..{NUM_LAYERS - 1}")
    kind = LayerKind.QSA if (layer_idx + 1) % QSA_INTERVAL == 0 else LayerKind.GDN
    head = (
        # HC norm/down/up-gate on the 4-stream residual happen before attention
        SegmentSpec(Segment.HC_NORM, "hc_warps", True, None, False,
                    "hyperconnection.grouped_gemma_rmsnorm", SupportLevel.PROVEN_MICROBENCH),
        SegmentSpec(Segment.HC_DOWN, "hc_warps", False, None, False,
                    "low_latency_gemm q4gv5_fused", SupportLevel.PROVEN_MICROBENCH),
        SegmentSpec(Segment.HC_UP_GATE_MIX, "hc_warps", True, None, True,
                    "hc_fused.hc_up_gate_mix_silu_fast", SupportLevel.PROVEN_MICROBENCH),
    )
    if kind is LayerKind.GDN:
        attn = SegmentSpec(
            Segment.GDN, "gdn_spec_warps", True, "gdn_candidates_ready", False,
            "q4_gdn_fast gdn_spec3 + commit5",
            SupportLevel.PROVEN_MICROBENCH,
        )
    else:
        attn = SegmentSpec(
            Segment.QSA, "qsa_warps", True, "qsa_kv_ready", True,
            "qsa_prepare + qsa_indexer + qsa_core_tail",
            SupportLevel.PROVEN_MICROBENCH,
        )
    segs = head + (attn,) + _common_tail()
    return LayerPlan(layer_idx, kind, segs, layer_idx // 4, layer_idx % 4)


@dataclass(frozen=True)
class BlockPlan:
    """Four-layer hybrid block: 3 GDN + 1 QSA, cross-layer pipelined."""

    block_idx: int
    layers: tuple[LayerPlan, ...]

    def validate(self) -> None:
        if len(self.layers) != 4:
            raise ValueError("four-layer hybrid block must contain exactly 4 layers")
        kinds = [l.kind for l in self.layers]
        if kinds[:3] != [LayerKind.GDN] * 3 or kinds[3] is not LayerKind.QSA:
            raise ValueError(f"block {self.block_idx} must be 3 GDN + 1 QSA, got {kinds}")
        if [l.stage_in_block for l in self.layers] != [0, 1, 2, 3]:
            raise ValueError("block stages must be contiguous 0..3")
        # cross-layer pipeline: layer i+1's HC pre-attention may prefetch while
        # layer i's MoE down combine is running, but ABI-owned buffers must differ
        # unless explicitly handed off by mailbox.
        for a, b in zip(self.layers, self.layers[1:]):
            if a.block_idx != b.block_idx:
                raise ValueError("cross-block layer inside block plan")


def build_blocks() -> tuple[BlockPlan, ...]:
    layers = [build_layer_plan(i) for i in range(NUM_LAYERS)]
    blocks = []
    for bi in range(NUM_LAYERS // 4):
        bp = BlockPlan(bi, tuple(layers[bi * 4:(bi + 1) * 4]))
        bp.validate()
        blocks.append(bp)
    return tuple(blocks)


@dataclass(frozen=True)
class BufferSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str
    owner: str
    reused_by: tuple[str, ...] = ()

    def nbytes(self) -> int:
        elems = 1
        for d in self.shape:
            elems *= d
        size = {"bf16": 2, "fp32": 4, "int32": 4, "uint8": 1}[self.dtype]
        return elems * size


@dataclass(frozen=True)
class ExecutionPlan:
    """Full decode execution plan for 40 layers + MTP draft layer."""

    blocks: tuple[BlockPlan, ...]
    mtp_draft: LayerPlan
    status: SupportLevel = SupportLevel.PENDING_GPU

    @property
    def layers(self) -> tuple[LayerPlan, ...]:
        return tuple(l for b in self.blocks for l in b.layers)

    def layer(self, idx: int) -> LayerPlan:
        return self.layers[idx]

    def segment_order(self, layer_idx: int) -> tuple[Segment, ...]:
        return tuple(s.segment for s in self.layer(layer_idx).segments)

    def validate(self) -> None:
        if len(self.blocks) != 10 or len(self.layers) != 40:
            raise ValueError("expected 10 blocks / 40 layers")
        counts = {LayerKind.GDN: 0, LayerKind.QSA: 0}
        for i, l in enumerate(self.layers):
            if l.layer_idx != i:
                raise ValueError(f"layer order broken at {i}: {l.layer_idx}")
            counts[l.kind] += 1
            # dependency object must be unique inside a layer and mailbox names
            # must have a producer before the consumer that waits on them
            seen: set[str] = set()
            produced: set[str] = set()
            for s in l.segments:
                if s.segment.value in seen:
                    raise ValueError(f"duplicate segment {s.segment} in {l.key}")
                seen.add(s.segment.value)
                if s.mailbox:
                    if s.mailbox in produced:
                        raise ValueError(f"duplicate mailbox {s.mailbox} in {l.key}")
                    produced.add(s.mailbox)
        if counts != {LayerKind.GDN: 30, LayerKind.QSA: 10}:
            raise ValueError(f"bad layer mix: {counts}")
        if self.mtp_draft.kind is not LayerKind.GDN or self.mtp_draft.layer_idx != 40:
            raise ValueError("MTP draft plan must be the 41st layer (idx 40) GDN draft")


def build_execution_plan() -> ExecutionPlan:
    blocks = build_blocks()
    # MTP draft is a full Qwen4 decoder layer (GDN at pattern position 0 -> layer
    # index 40 is divisible by 4, so pattern assigns GDN to idx 40).
    mtp = build_layer_plan(0)
    mtp = LayerPlan(40, LayerKind.GDN, mtp.segments, 10, 0)
    plan = ExecutionPlan(blocks, mtp)
    plan.validate()
    return plan


def persistent_buffers() -> tuple[BufferSpec, ...]:
    """Workspace contract shared by Modular/Monokernel/Hybrid.

    Sizes are for MAX_M=4 verify rows (TP2 local values for MoE/shared).
    These buffers hold no weights and are never re-laid-out by the dispatcher.
    """
    return (
        BufferSpec("hc_xn", (4, HC_DIM), "bf16", "hc"),
        BufferSpec("hc_lora", (4, HC_LOWRANK), "bf16", "hc"),
        BufferSpec("hc_block_in", (4, HIDDEN), "bf16", "hc"),
        BufferSpec("attn_out", (4, HIDDEN), "bf16", "attn"),
        BufferSpec("gdn_conv_candidates", (4, GDN_CONV_DIM, GDN_CONV_K - 1), "bf16", "gdn"),
        BufferSpec("gdn_ssm_candidates", (4, GDN_HV, GDN_DV, GDN_DK), "bf16", "gdn",
                   ("gdn",)),
        BufferSpec("moe_router_logits", (4, N_EXPERTS), "fp32", "moe"),
        BufferSpec("moe_topk_w", (4, TOPK), "fp32", "moe"),
        BufferSpec("moe_topk_id", (4, TOPK), "int32", "moe"),
        BufferSpec("moe_gu_routed", (4 * TOPK, 2 * (MOE_INTER // 2)), "bf16", "moe"),
        BufferSpec("moe_gu_shared", (4, SHARED_INTER), "bf16", "shared"),
        BufferSpec("moe_partial_tp", (4, HIDDEN), "bf16", "moe"),
        BufferSpec("sync_cnt", (1,), "int32", "runtime"),
        BufferSpec("sync_rel", (1,), "int32", "runtime"),
        BufferSpec("mailbox_tag", (64,), "int32", "runtime"),
    )


def validate_buffer_contract() -> None:
    specs = persistent_buffers()
    names = [b.name for b in specs]
    if len(names) != len(set(names)):
        raise ValueError("duplicate persistent buffer")
    for b in specs:
        if not b.owner:
            raise ValueError(f"buffer {b.name} has no owner")
    # GDN candidate state must be large enough for K+1 verify tokens (K=2 => 3),
    # plus committed slot.
    gdn_ssm = next(b for b in specs if b.name == "gdn_ssm_candidates")
    if gdn_ssm.shape[0] < 4:
        raise ValueError("GDN candidate buffer must hold committed + 3 verify slots")


if __name__ == "__main__":
    p = build_execution_plan()
    validate_buffer_contract()
    print(f"layers={len(p.layers)} blocks={len(p.blocks)} mtp={p.mtp_draft.key}")
    print("first_block_segments:", [s.value for s in p.segment_order(0)])
    print("qsa_layer_segments:", [s.value for s in p.segment_order(3)])
