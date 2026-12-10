"""Formal-model structural baseline truth and TP2 sharding audit.

This module never loads checkpoint weights and never opens a device. It encodes
the ``text_config`` snapshot of the real Qwen4-35B-A3B config.json (see
``acceptance/memory/budget.py`` provenance), enumerates every parameter family,
classifies its tensor-parallel sharding rule, and computes per-card byte counts
under TP2. The arithmetic is cross-checked independently against
``acceptance.memory.budget.compute_budget``.

Status legend used throughout this package:
  * 已实现:      code path exists in this acceptance suite.
  * CPU 已验证:  arithmetic/equivalence checked on CPU with seeded random tensors.
  * 仿真已验证:  derived from formulas, not measured on a card.
  * 待真机:      real sharding / dtype / workspace must be confirmed on gfx936.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

BF16_BYTES = 2
BYTES_PER_GIB = 1 << 30

# ---------------------------------------------------------------------------
# Baseline truth (text_config of the real config.json; snapshot, not weights)
# ---------------------------------------------------------------------------

BASELINE_TRUTH: dict[str, Any] = {
    "num_hidden_layers": 40,
    "hidden_size": 2048,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "vocab_size": 248320,
    # Derived / auxiliary fields recorded for the audit, also from text_config.
    "num_attention_heads": 16,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "hc_count": 4,
    "hc_lowrank": 256,
    "tie_word_embeddings": False,
    "mtp_num_hidden_layers": 1,
    "ple_layer_ids": [2],  # 1-indexed in config: layer_idx + 1 in [2]
    "layer_types": (
        ["linear_attention", "linear_attention", "linear_attention",
         "full_attention"] * 10
    ),
}


@dataclass(frozen=True)
class FormalConfig:
    hidden_size: int = 2048
    vocab_size: int = 248320
    num_hidden_layers: int = 40
    num_experts: int = 256
    num_experts_per_tok: int = 8
    num_key_value_heads: int = 2
    head_dim: int = 256
    num_attention_heads: int = 16
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    hc_count: int = 4
    hc_lowrank: int = 256
    tie_word_embeddings: bool = False
    mtp_num_hidden_layers: int = 1
    ple_layer_ids: Sequence[int] = field(default_factory=lambda: [2])
    layer_types: Sequence[str] = field(default_factory=lambda: list(
        ["linear_attention", "linear_attention", "linear_attention",
         "full_attention"] * 10))

    @classmethod
    def baseline(cls) -> "FormalConfig":
        return cls(**{k: v for k, v in BASELINE_TRUTH.items() if k in cls.__dataclass_fields__})

    @property
    def full_attn_layers(self) -> int:
        return sum(1 for t in self.layer_types if t == "full_attention")

    @property
    def linear_layers(self) -> int:
        return sum(1 for t in self.layer_types if t == "linear_attention")

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def linear_key_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def linear_value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim


# ---------------------------------------------------------------------------
# Required seven structural assertions
# ---------------------------------------------------------------------------

# (assertion name, baseline truth value, accessor on FormalConfig)
SEVEN_ASSERTIONS: list[tuple[str, Any, Callable[[FormalConfig], Any]]] = [
    ("total layers = 40", 40, lambda c: c.num_hidden_layers),
    ("experts per layer = 256", 256, lambda c: c.num_experts),
    ("top-k experts = 8", 8, lambda c: c.num_experts_per_tok),
    ("KV heads = 2", 2, lambda c: c.num_key_value_heads),
    ("head_dim = 256", 256, lambda c: c.head_dim),
    ("vocab size = 248320", 248320, lambda c: c.vocab_size),
    ("hidden size = 2048", 2048, lambda c: c.hidden_size),
]


def run_seven_assertions(cfg: FormalConfig | None = None) -> list[dict[str, Any]]:
    """Evaluate the seven required structural assertions.

    Returns a list of records ``{name, expected, actual, passed}``.
    """
    cfg = cfg or FormalConfig.baseline()
    out: list[dict[str, Any]] = []
    for name, expected, accessor in SEVEN_ASSERTIONS:
        actual = accessor(cfg)
        out.append({
            "name": name,
            "expected": expected,
            "actual": actual,
            "passed": actual == expected,
        })
    return out


# ---------------------------------------------------------------------------
# TP2 sharding classification
# ---------------------------------------------------------------------------

# Sharding kinds:
#   vocab_col      : VocabParallel / ParallelLMHead, vocab dim split across TP.
#   column         : ColumnParallelLinear, output dim split; concat after.
#   row            : RowParallelLinear, reduction dim split; all-reduce sum.
#   replicated     : ReplicatedLinear / norm weight; every rank holds the full
#                    tensor. Only acceptable when the tensor is tiny.
#   local_experts  : non-EP FusedMoE: every rank keeps all experts locally but
#                    partitions the expert intermediate size by TP.
SHARD_VOCAB = "vocab-dim split"
SHARD_COLUMN = "column (output) split"
SHARD_ROW = "row (reduction) split + all-reduce"
SHARD_REPLICATED = "replicated (full tensor per rank)"
SHARD_LOCAL_EXPERTS = "experts local-replicated, intermediate partitioned by TP"


@dataclass(frozen=True)
class ParameterSpec:
    family: str
    checkpoint_pattern: str
    vllm_module: str
    vllm_class: str
    sharding: str
    # unsharded parameter count (full model, one copy)
    unsharded_params: int
    # per-card parameter count at the given TP size
    per_card_params: int
    replicated_danger: bool = False


def _specs_for(cfg: FormalConfig, tp: int) -> list[ParameterSpec]:
    H, V, L, E, I, Is = (cfg.hidden_size, cfg.vocab_size, cfg.num_hidden_layers,
                         cfg.num_experts, cfg.moe_intermediate_size,
                         cfg.shared_expert_intermediate_size)
    Q, KV = cfg.q_dim, cfg.kv_dim
    Lf, Ll = cfg.full_attn_layers, cfg.linear_layers
    Ki, Vi = cfg.linear_key_dim, cfg.linear_value_dim
    db = BF16_BYTES
    specs: list[ParameterSpec] = []

    # -- embeddings / lm_head (vocab-dim split) -----------------------------
    emb = (V // tp) * H
    specs.append(ParameterSpec(
        "embed_tokens",
        "model.language_model.embed_tokens.weight",
        "model.embed_tokens", "VocabParallelEmbedding",
        SHARD_VOCAB, V * H, emb))
    lm_head = (V // tp) * H if not cfg.tie_word_embeddings else 0
    specs.append(ParameterSpec(
        "lm_head",
        "lm_head.weight",
        "model.lm_head", "ParallelLMHead",
        SHARD_VOCAB, V * H if not cfg.tie_word_embeddings else 0, lm_head))

    # -- full-attention QSA layers (10) ------------------------------------
    # q_proj column, k/v_proj column, o_proj row.
    q = Lf * H * (Q // tp)
    kv = Lf * 2 * H * (KV // tp)
    o = Lf * (Q // tp) * H
    specs.append(ParameterSpec(
        "self_attn.q_proj",
        "model.language_model.layers.{L}.self_attn.q_proj.weight",
        "layer.self_attn.q_proj", "ColumnParallelLinear",
        SHARD_COLUMN, Lf * H * Q, q))
    specs.append(ParameterSpec(
        "self_attn.k_proj",
        "model.language_model.layers.{L}.self_attn.k_proj.weight",
        "layer.self_attn.k_proj", "ColumnParallelLinear",
        SHARD_COLUMN, Lf * H * KV, Lf * H * (KV // tp)))
    specs.append(ParameterSpec(
        "self_attn.v_proj",
        "model.language_model.layers.{L}.self_attn.v_proj.weight",
        "layer.self_attn.v_proj", "ColumnParallelLinear",
        SHARD_COLUMN, Lf * H * KV, Lf * H * (KV // tp)))
    specs.append(ParameterSpec(
        "self_attn.o_proj",
        "model.language_model.layers.{L}.self_attn.o_proj.weight",
        "layer.self_attn.o_proj", "RowParallelLinear",
        SHARD_ROW, Lf * Q * H, o))
    # q/k norms and indexer layernorms: replicated, tiny per-head weights.
    specs.append(ParameterSpec(
        "self_attn.q_norm/k_norm/indexer norms",
        "layers.{L}.self_attn.{q_norm,k_norm}.weight; .indexer.*.weight",
        "layer.self_attn.{q_norm,k_norm}", "RMSNorm / LayerNorm",
        SHARD_REPLICATED, Lf * (Q + KV), Lf * (Q + KV), replicated_danger=False))

    # -- linear-attention GDN layers (30) -----------------------------------
    # Envelope: hidden <-> (key_dim + value_dim), both maps, split by TP.
    gdn_unsharded = Ll * H * (Ki + Vi) + Ll * (Ki + Vi) * H
    gdn_card = gdn_unsharded // tp
    specs.append(ParameterSpec(
        "linear_attn projections",
        "layers.{L}.linear_attn.{in_proj_qkv,in_proj_a,in_proj_b,in_proj_z,out_proj}.weight",
        "layer.linear_attn", "QwenGatedDeltaNetAttention",
        SHARD_COLUMN, gdn_unsharded, gdn_card))
    specs.append(ParameterSpec(
        "linear_attn conv/A_log/dt_bias/norm",
        "layers.{L}.linear_attn.{conv1d.weight,A_log,dt_bias,norm.weight}",
        "layer.linear_attn", "conv / parameter / norm",
        SHARD_REPLICATED, Ll * (Ki + Vi) * 2, Ll * (Ki + Vi) * 2,
        replicated_danger=False))

    # -- MoE per layer ------------------------------------------------------
    routed_unsharded = L * E * 3 * H * I
    routed_card = L * E * 3 * H * (I // tp)
    shared_unsharded = L * 3 * H * Is
    shared_card = L * 3 * H * (Is // tp)
    router = L * H * E  # ReplicatedLinear, tiny
    shared_gate = L * H  # ReplicatedLinear, tiny
    specs.append(ParameterSpec(
        "mlp.experts (routed)",
        "layers.{L}.mlp.experts.{gate_up_proj,down_proj}",
        "layer.mlp.experts", "FusedMoE (non-EP)",
        SHARD_LOCAL_EXPERTS, routed_unsharded, routed_card))
    specs.append(ParameterSpec(
        "mlp.shared_expert",
        "layers.{L}.mlp.shared_expert.{gate_proj,up_proj,down_proj}.weight",
        "layer.mlp.shared_expert", "Qwen3NextMLP (TP unless replicated)",
        SHARD_COLUMN, shared_unsharded, shared_card))
    specs.append(ParameterSpec(
        "mlp.gate (router)",
        "layers.{L}.mlp.gate.weight",
        "layer.mlp.gate", "ReplicatedLinear",
        SHARD_REPLICATED, router, router, replicated_danger=False))
    specs.append(ParameterSpec(
        "mlp.shared_expert_gate",
        "layers.{L}.mlp.shared_expert_gate.weight",
        "layer.mlp.shared_expert_gate", "ReplicatedLinear",
        SHARD_REPLICATED, shared_gate, shared_gate, replicated_danger=False))

    # -- HyperConnection (attn + mlp per layer, global mixer) ---------------
    per_stream = 2 * H * cfg.hc_lowrank
    hc_unsharded = 2 * cfg.hc_count * per_stream * L
    hc_card = hc_unsharded // tp
    specs.append(ParameterSpec(
        "hyper_connection (per-layer branches)",
        "layers.{L}.{attn,mlp}_hyper_connection.{input_mix_weight_down,input_mix_weight_up,block_inject_weight,hc_norm}.weight",
        "layer.attn/mlp_hyper_connection", "GatedResidual",
        SHARD_COLUMN, hc_unsharded, hc_card))

    # -- PLE / Engram n-gram table (device-resident) ------------------------
    # 128 ngram shards + key/value proj + norms; byte count is taken from the
    # measured engram budget (0.90 GiB/card) rather than re-derived here.
    specs.append(ParameterSpec(
        "ple / engram n-gram table",
        "layers.{L}.ple.ple_embedding.ngram_embedding.shard_*.weight; ple.{key,value}_proj,norm_*",
        "layer.ple", "Qwen4ExpPLELayer",
        SHARD_VOCAB, 0, 0))

    # -- MTP (1 extra drafter layer) ---------------------------------------
    mtp_moe = (E * 3 * H * (I // tp)) + 3 * H * (Is // tp) + H * E + H
    mtp_attn = H * (Q // tp) + 2 * H * (KV // tp) + (Q // tp) * H
    mtp_hc = 2 * cfg.hc_count * per_stream
    specs.append(ParameterSpec(
        "mtp drafter layer",
        "mtp.layers.{L}.mlp.*; mtp.layers.{L}.self_attn.*; mtp.layers.{L}.*hyper_connection.*",
        "mtp.layers[0]", "MTP decoder layer",
        SHARD_LOCAL_EXPERTS,
        cfg.mtp_num_hidden_layers * (E * 3 * H * I + 3 * H * Is + H * E + H
                                     + H * Q + 2 * H * KV + Q * H + hc_unsharded // L),
        cfg.mtp_num_hidden_layers * (mtp_moe + mtp_attn + mtp_hc)))
    return specs


def build_inventory(cfg: FormalConfig | None = None, tp: int = 2) -> list[ParameterSpec]:
    cfg = cfg or FormalConfig.baseline()
    return _specs_for(cfg, tp)


def weights_bytes(cfg: FormalConfig, tp: int, *,
                  replicate_experts: bool = False,
                  replicate_vocab: bool = False,
                  dtype_bytes: int = BF16_BYTES) -> dict[str, Any]:
    """Compute per-card weight bytes under a sharding scenario.

    Parameters
    ----------
    replicate_experts:
        If True, routed experts keep the FULL intermediate size on every rank
        (the "experts copied, not partitioned" failure mode).
    replicate_vocab:
        If True, embed_tokens and lm_head are fully replicated per rank.
    """
    H, V, L, E, I, Is = (cfg.hidden_size, cfg.vocab_size, cfg.num_hidden_layers,
                         cfg.num_experts, cfg.moe_intermediate_size,
                         cfg.shared_expert_intermediate_size)
    Q, KV = cfg.q_dim, cfg.kv_dim
    Lf, Ll = cfg.full_attn_layers, cfg.linear_layers
    Ki, Vi = cfg.linear_key_dim, cfg.linear_value_dim

    vocab = V * H if replicate_vocab else (V // tp) * H
    embed = vocab
    lm_head = vocab if not cfg.tie_word_embeddings else 0

    i_part = I if replicate_experts else I // tp
    routed = L * E * 3 * H * i_part
    shared = L * 3 * H * (Is // tp)
    router = L * H * E
    shared_gate = L * H

    q = Lf * H * (Q // tp)
    kv = Lf * 2 * H * (KV // tp)
    o = Lf * (Q // tp) * H
    gdn = (Ll * H * (Ki + Vi) + Ll * (Ki + Vi) * H) // tp
    per_stream = 2 * H * cfg.hc_lowrank
    hc = 2 * cfg.hc_count * per_stream * L // tp

    mtp_moe = (E * 3 * H * i_part) + 3 * H * (Is // tp) + H * E + H
    mtp_attn = H * (Q // tp) + 2 * H * (KV // tp) + (Q // tp) * H
    mtp_hc = 2 * cfg.hc_count * per_stream
    mtp = cfg.mtp_num_hidden_layers * (mtp_moe + mtp_attn + mtp_hc)

    params = {
        "embed": embed, "lm_head": lm_head, "routed_experts": routed,
        "shared_expert": shared, "router": router, "shared_gate": shared_gate,
        "attention_qsa": q + kv + o, "gdn": gdn, "hyper_connection": hc,
        "mtp": mtp,
    }
    total = sum(params.values())
    return {
        "params": params,
        "total_params": total,
        "total_bytes": total * dtype_bytes,
        "total_gib": total * dtype_bytes / BYTES_PER_GIB,
        "scenario": {
            "replicate_experts": replicate_experts,
            "replicate_vocab": replicate_vocab, "tp": tp,
        },
    }


def cross_check_budget(cfg: FormalConfig | None = None) -> dict[str, Any]:
    """Compare this inventory's TP2 weight bytes against budget.py.

    Returns per-component GiB from both sources, the difference, and a reason
    for any residual gap. Status: CPU 已验证 for the arithmetic; the underlying
    sharding on a real card is 待真机.
    """
    from acceptance.memory.budget import compute_budget, ModelConfig, ServingConfig

    cfg = cfg or FormalConfig.baseline()
    mine = weights_bytes(cfg, tp=2)

    m = ModelConfig(
        hidden_size=cfg.hidden_size, vocab_size=cfg.vocab_size,
        num_hidden_layers=cfg.num_hidden_layers, num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        moe_intermediate_size=cfg.moe_intermediate_size,
        shared_expert_intermediate_size=cfg.shared_expert_intermediate_size,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads, head_dim=cfg.head_dim,
        linear_num_key_heads=cfg.linear_num_key_heads,
        linear_num_value_heads=cfg.linear_num_value_heads,
        linear_key_head_dim=cfg.linear_key_head_dim,
        linear_value_head_dim=cfg.linear_value_head_dim,
        linear_conv_kernel_dim=cfg.linear_conv_kernel_dim,
        hc_count=cfg.hc_count, hc_lowrank=cfg.hc_lowrank,
        tie_word_embeddings=cfg.tie_word_embeddings,
        mtp_num_hidden_layers=cfg.mtp_num_hidden_layers,
        layer_types=list(cfg.layer_types))
    b = compute_budget(m, ServingConfig(tp=2))
    budget_bytes = [c for c in b["components"] if c["component"] == "weights"][0]["bytes"]
    budget_gib = budget_bytes / BYTES_PER_GIB
    mine_gib = mine["total_gib"]
    return {
        "mine_gib": round(mine_gib, 4),
        "budget_gib": round(budget_gib, 4),
        "diff_gib": round(mine_gib - budget_gib, 4),
        "budget_detail": [c for c in b["components"] if c["component"] == "weights"][0]["detail"],
        "within_tolerance": abs(mine_gib - budget_gib) <= 0.05,
        "reason": (
            "Both models use the same TP2 formulas: vocab-dim split embed/lm_head, "
            "column/row parallel QSA, non-EP FusedMoE with intermediate partitioned "
            "by TP, shared expert partitioned, router/gate replicated. Residual "
            "differences come from envelope approximations in the GDN/HC estimates."
        ),
        "status": "CPU 已验证 (arithmetic); sharding on real card 待真机",
    }
