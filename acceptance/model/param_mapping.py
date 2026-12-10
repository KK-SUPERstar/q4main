"""Checkpoint -> vLLM parameter name mapping for the formal Qwen4 model.

The checkpoint manifest (``model.safetensors.index.json``) stores tensors under
``model.language_model.layers.{L}.*`` and ``mtp.layers.{L}.*``. At load time the
vLLM model exposes ``model.embed_tokens``, ``layer.self_attn.*``, ``layer.mlp.*``
etc. This table records every text-model family, the checkpoint pattern, the
vLLM-side module, the owning layer class, and the sharding rule. A missing row
is a defect: a tiny-model pass cannot catch a dimension mismatch that only
appears on the formal checkpoint.

Vision-tower tensors (``model.visual.*``) are out of scope for this text-model
audit and are listed only as excluded.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# (checkpoint pattern, vLLM module, vLLM class, role, sharding rule)
MAPPING: list[tuple[str, str, str, str, str]] = [
    # --- embeddings / head ------------------------------------------------
    ("model.language_model.embed_tokens.weight",
     "model.embed_tokens", "VocabParallelEmbedding",
     "token embedding table", "vocab-dim split over TP"),
    ("lm_head.weight",
     "model.lm_head", "ParallelLMHead",
     "final logits projection", "vocab-dim split over TP"),

    # --- full-attention (QSA) layers, 10 layers ---------------------------
    ("model.language_model.layers.{L}.self_attn.q_proj.weight",
     "layer.self_attn.q_proj", "ColumnParallelLinear",
     "query projection", "column (output) split"),
    ("model.language_model.layers.{L}.self_attn.k_proj.weight",
     "layer.self_attn.k_proj", "ColumnParallelLinear",
     "key projection", "column (output) split"),
    ("model.language_model.layers.{L}.self_attn.v_proj.weight",
     "layer.self_attn.v_proj", "ColumnParallelLinear",
     "value projection", "column (output) split"),
    ("model.language_model.layers.{L}.self_attn.o_proj.weight",
     "layer.self_attn.o_proj", "RowParallelLinear",
     "attention output projection", "row (reduction) split + all-reduce"),
    ("model.language_model.layers.{L}.self_attn.q_norm.weight",
     "layer.self_attn.q_norm", "RMSNorm",
     "query head norm", "replicated (tiny)"),
    ("model.language_model.layers.{L}.self_attn.k_norm.weight",
     "layer.self_attn.k_norm", "RMSNorm",
     "key head norm", "replicated (tiny)"),
    ("model.language_model.layers.{L}.self_attn.indexer.index_qk_proj.weight",
     "layer.self_attn.indexer.index_qk_proj", "ParallelLinear",
     "QSA indexer QK projection", "column split"),
    ("model.language_model.layers.{L}.self_attn.indexer.q_layernorm.weight",
     "layer.self_attn.indexer.q_layernorm", "LayerNorm",
     "indexer query norm", "replicated (tiny)"),
    ("model.language_model.layers.{L}.self_attn.indexer.k_layernorm.weight",
     "layer.self_attn.indexer.k_layernorm", "LayerNorm",
     "indexer key norm", "replicated (tiny)"),

    # --- linear-attention GDN layers, 30 layers --------------------------
    ("model.language_model.layers.{L}.linear_attn.in_proj_qkv.weight",
     "layer.linear_attn.in_proj_qkv", "ParallelLinear",
     "GDN QKV projection", "column split"),
    ("model.language_model.layers.{L}.linear_attn.in_proj_a.weight",
     "layer.linear_attn.in_proj_a", "ParallelLinear",
     "GDN A (delta) projection", "column split"),
    ("model.language_model.layers.{L}.linear_attn.in_proj_b.weight",
     "layer.linear_attn.in_proj_b", "ParallelLinear",
     "GDN B (beta) projection", "column split"),
    ("model.language_model.layers.{L}.linear_attn.in_proj_z.weight",
     "layer.linear_attn.in_proj_z", "ParallelLinear",
     "GDN gate projection", "column split"),
    ("model.language_model.layers.{L}.linear_attn.out_proj.weight",
     "layer.linear_attn.out_proj", "RowParallelLinear",
     "GDN output projection", "row split + all-reduce"),
    ("model.language_model.layers.{L}.linear_attn.conv1d.weight",
     "layer.linear_attn.conv1d", "Conv1d",
     "GDN short convolution", "replicated"),
    ("model.language_model.layers.{L}.linear_attn.A_log",
     "layer.linear_attn.A_log", "parameter",
     "GDN decay log parameter", "replicated"),
    ("model.language_model.layers.{L}.linear_attn.dt_bias",
     "layer.linear_attn.dt_bias", "parameter",
     "GDN delta-t bias", "replicated"),
    ("model.language_model.layers.{L}.linear_attn.norm.weight",
     "layer.linear_attn.norm", "RMSNorm",
     "GDN input norm", "replicated (tiny)"),

    # --- MoE -------------------------------------------------------------
    ("model.language_model.layers.{L}.mlp.experts.gate_up_proj",
     "layer.mlp.experts.gate_up", "FusedMoE",
     "routed expert gate+up projection",
     "experts local-replicated, intermediate partitioned by TP"),
    ("model.language_model.layers.{L}.mlp.experts.down_proj",
     "layer.mlp.experts.down", "FusedMoE",
     "routed expert down projection",
     "experts local-replicated, intermediate partitioned by TP"),
    ("model.language_model.layers.{L}.mlp.gate.weight",
     "layer.mlp.gate", "ReplicatedLinear",
     "router (gate) logits", "replicated (tiny: H x E)"),
    ("model.language_model.layers.{L}.mlp.shared_expert.gate_proj.weight",
     "layer.mlp.shared_expert.gate_proj", "Qwen3NextMLP",
     "shared expert gate", "TP partitioned unless replicate_shared_expert"),
    ("model.language_model.layers.{L}.mlp.shared_expert.up_proj.weight",
     "layer.mlp.shared_expert.up_proj", "Qwen3NextMLP",
     "shared expert up", "TP partitioned unless replicate_shared_expert"),
    ("model.language_model.layers.{L}.mlp.shared_expert.down_proj.weight",
     "layer.mlp.shared_expert.down_proj", "Qwen3NextMLP",
     "shared expert down", "TP partitioned unless replicate_shared_expert"),
    ("model.language_model.layers.{L}.mlp.shared_expert_gate.weight",
     "layer.mlp.shared_expert_gate", "ReplicatedLinear",
     "shared expert enable gate", "replicated (tiny: H)"),

    # --- HyperConnection branches ---------------------------------------
    ("model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_down.weight",
     "layer.attn_hyper_connection.input_mix_weight_down", "GatedResidual",
     "HC attn branch down projection", "column split"),
    ("model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_up.weight",
     "layer.attn_hyper_connection.input_mix_weight_up", "GatedResidual",
     "HC attn branch up projection", "row split"),
    ("model.language_model.layers.{L}.attn_hyper_connection.block_inject_weight.weight",
     "layer.attn_hyper_connection.block_inject_weight", "GatedResidual",
     "HC attn injection weight", "column split (packed with down)"),
    ("model.language_model.layers.{L}.attn_hyper_connection.hc_norm.weight",
     "layer.attn_hyper_connection.hc_norm", "RMSNorm",
     "HC attn branch norm", "replicated (tiny)"),
    ("model.language_model.layers.{L}.mlp_hyper_connection.input_mix_weight_down.weight",
     "layer.mlp_hyper_connection.input_mix_weight_down", "GatedResidual",
     "HC mlp branch down projection", "column split"),
    ("model.language_model.layers.{L}.mlp_hyper_connection.input_mix_weight_up.weight",
     "layer.mlp_hyper_connection.input_mix_weight_up", "GatedResidual",
     "HC mlp branch up projection", "row split"),
    ("model.language_model.layers.{L}.mlp_hyper_connection.block_inject_weight.weight",
     "layer.mlp_hyper_connection.block_inject_weight", "GatedResidual",
     "HC mlp injection weight", "column split (packed with down)"),
    ("model.language_model.layers.{L}.mlp_hyper_connection.hc_norm.weight",
     "layer.mlp_hyper_connection.hc_norm", "RMSNorm",
     "HC mlp branch norm", "replicated (tiny)"),
    ("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
     "model.hyper_connection_mixer.input_mix_weight_down", "GatedResidual",
     "global HC mixer down projection", "column split"),
    ("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
     "model.hyper_connection_mixer.input_mix_weight_up", "GatedResidual",
     "global HC mixer up projection", "row split"),
    ("model.language_model.hyper_connection_mixer.hc_norm.weight",
     "model.hyper_connection_mixer.hc_norm", "RMSNorm",
     "global HC mixer norm", "replicated (tiny)"),

    # --- PLE / Engram n-gram embedding (layer id 2, 1-indexed) ------------
    ("model.language_model.layers.{L}.ple.ple_embedding.ngram_embedding.shard_*.weight",
     "layer.ple.ple_embedding.ngram_embedding", "PLE n-gram table",
     "engram n-gram lookup (128 shards)", "device-resident, vocab-dim sharded"),
    ("model.language_model.layers.{L}.ple.key_proj.weight",
     "layer.ple.kv_proj (key slot)", "ParallelLinear",
     "PLE key projection", "column split"),
    ("model.language_model.layers.{L}.ple.value_proj.weight",
     "layer.ple.kv_proj (value slot)", "ParallelLinear",
     "PLE value projection", "column split"),
    ("model.language_model.layers.{L}.ple.norm_query.weight",
     "layer.ple.norm_query", "RMSNorm", "PLE query norm", "replicated (tiny)"),
    ("model.language_model.layers.{L}.ple.norm_key.weight",
     "layer.ple.norm_key", "RMSNorm", "PLE key norm", "replicated (tiny)"),
    ("model.language_model.layers.{L}.ple.norm_conv.weight",
     "layer.ple.norm_conv", "RMSNorm", "PLE conv norm", "replicated (tiny)"),
    ("model.language_model.layers.{L}.ple.conv1d.weight",
     "layer.ple.conv1d", "Conv1d", "PLE convolution", "replicated"),
    ("model.language_model.layers.{L}.ple.ple_embedding.layer_multipliers",
     "layer.ple.ple_embedding.layer_multipliers", "parameter",
     "PLE per-shard multiplier", "replicated"),

    # --- MTP drafter (1 layer) -------------------------------------------
    ("mtp.fc_embedding.weight",
     "mtp.fc_embedding", "ParallelLinear",
     "MTP embedding feature projection", "column split"),
    ("mtp.fc_hidden.weight",
     "mtp.fc_hidden", "ParallelLinear",
     "MTP hidden feature projection", "column split"),
    ("mtp.pre_fc_norm_embedding.weight",
     "mtp.pre_fc_norm_embedding", "RMSNorm",
     "MTP embedding input norm", "replicated (tiny)"),
    ("mtp.pre_fc_norm_hidden.weight",
     "mtp.pre_fc_norm_hidden", "RMSNorm",
     "MTP hidden input norm", "replicated (tiny)"),
    ("mtp.layers.{L}.self_attn.q_proj.weight",
     "mtp.layers[0].self_attn.q_proj", "ColumnParallelLinear",
     "MTP query projection", "column split"),
    ("mtp.layers.{L}.self_attn.k_proj.weight",
     "mtp.layers[0].self_attn.k_proj", "ColumnParallelLinear",
     "MTP key projection", "column split"),
    ("mtp.layers.{L}.self_attn.v_proj.weight",
     "mtp.layers[0].self_attn.v_proj", "ColumnParallelLinear",
     "MTP value projection", "column split"),
    ("mtp.layers.{L}.self_attn.o_proj.weight",
     "mtp.layers[0].self_attn.o_proj", "RowParallelLinear",
     "MTP output projection", "row split + all-reduce"),
    ("mtp.layers.{L}.mlp.experts.gate_up_proj",
     "mtp.layers[0].mlp.experts.gate_up", "FusedMoE",
     "MTP routed expert gate+up", "intermediate partitioned by TP"),
    ("mtp.layers.{L}.mlp.experts.down_proj",
     "mtp.layers[0].mlp.experts.down", "FusedMoE",
     "MTP routed expert down", "intermediate partitioned by TP"),
    ("mtp.layers.{L}.mlp.gate.weight",
     "mtp.layers[0].mlp.gate", "ReplicatedLinear",
     "MTP router", "replicated (tiny)"),
    ("mtp.layers.{L}.mlp.shared_expert.gate_proj.weight",
     "mtp.layers[0].mlp.shared_expert.gate_proj", "Qwen3NextMLP",
     "MTP shared expert gate", "TP partitioned"),
    ("mtp.layers.{L}.mlp.shared_expert.up_proj.weight",
     "mtp.layers[0].mlp.shared_expert.up_proj", "Qwen3NextMLP",
     "MTP shared expert up", "TP partitioned"),
    ("mtp.layers.{L}.mlp.shared_expert.down_proj.weight",
     "mtp.layers[0].mlp.shared_expert.down_proj", "Qwen3NextMLP",
     "MTP shared expert down", "TP partitioned"),
    ("mtp.layers.{L}.mlp.shared_expert_gate.weight",
     "mtp.layers[0].mlp.shared_expert_gate", "ReplicatedLinear",
     "MTP shared expert gate", "replicated (tiny)"),
]

# Checkpoint families present in the real index.json that this text audit
# excludes (vision tower). Kept so the mapping validator can report them as
# out-of-scope rather than missing.
EXCLUDED_CHECKPOINT_PREFIXES = ("model.visual.",)


@dataclass(frozen=True)
class MappingRow:
    checkpoint_pattern: str
    vllm_module: str
    vllm_class: str
    role: str
    sharding: str


def rows() -> list[MappingRow]:
    return [MappingRow(*m) for m in MAPPING]


def validate() -> dict[str, Any]:
    """Check the mapping is internally complete.

    Every row must have a non-empty checkpoint pattern, vLLM module and class.
    Returns ``{rows, missing, passed}``; ``missing`` lists empty fields.
    """
    missing: list[str] = []
    for i, row in enumerate(rows()):
        for field_name in ("checkpoint_pattern", "vllm_module", "vllm_class", "role"):
            if not getattr(row, field_name):
                missing.append(f"row {i}:{field_name}")
    # Roles that must exist for the formal model to load.
    required_roles = {
        "token embedding table", "final logits projection",
        "query projection", "key projection", "value projection",
        "attention output projection", "router (gate) logits",
        "routed expert gate+up projection", "routed expert down projection",
        "shared expert enable gate",
    }
    present = {r.role for r in rows()}
    for role in required_roles:
        if role not in present:
            missing.append(f"required role missing: {role}")
    return {"rows": len(rows()), "missing": missing, "passed": not missing}
