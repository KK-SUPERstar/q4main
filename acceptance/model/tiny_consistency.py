"""Tiny Qwen4 vs formal-model consistency check.

The tiny model (``acceptance/ops_cpu/tiny_model.py``) keeps the module types and
the residual/Router/cache composition of the formal model but shrinks every
dimension. This module records the dimension mapping, the module-presence
checklist, and the explicit list of dimensions that, once scaled to formal
size, enter code paths the tiny model cannot exercise.

A green tiny-model run therefore does NOT imply a formal-model pass; the gaps
below are the ones to re-verify on CPU at formal operator shape and finally on
the real card.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .formal_config import FormalConfig


@dataclass(frozen=True)
class DimRow:
    formal_field: str
    formal_value: int
    tiny_field: str
    tiny_value: int
    note: str


def dimension_mapping() -> list[DimRow]:
    f = FormalConfig.baseline()
    return [
        DimRow("num_hidden_layers", f.num_hidden_layers, "layers", 2,
               "formal mixes 10 full-attn + 30 linear-attn layers; tiny has 2 homogeneous layers"),
        DimRow("hidden_size", f.hidden_size, "hidden", 32,
               "formal hidden feeds HC multi-stream repeat(1, hc_count=4)"),
        DimRow("num_experts", f.num_experts, "experts", 3,
               "formal routes 256 experts through FusedMoE grouped GEMM; tiny loops per expert"),
        DimRow("num_experts_per_tok", f.num_experts_per_tok, "(top-k, implicit)", 1,
               "tiny argmax selects one expert; formal top-8 weighted combine"),
        DimRow("num_key_value_heads", f.num_key_value_heads, "heads", 2,
               "tiny heads=kv heads (no GQA); formal GQA: 16 Q heads, 2 KV heads"),
        DimRow("num_attention_heads", f.num_attention_heads, "heads", 2,
               "formal Q heads 16; tiny collapses Q/KV heads to one count"),
        DimRow("head_dim", f.head_dim, "head_dim", 8,
               "formal head_dim 256 with partial rotary factor 0.25"),
        DimRow("vocab_size", f.vocab_size, "vocab", 24,
               "formal uses VocabParallelEmbedding + ParallelLMHead over 248320 tokens"),
        DimRow("moe_intermediate_size", f.moe_intermediate_size, "2*hidden", 64,
               "formal expert inner 512; squared-ReLU MoE activation"),
        DimRow("shared_expert_intermediate_size", f.shared_expert_intermediate_size,
               "(absent)", 0, "tiny has no shared expert branch"),
        DimRow("linear_num_key_heads", f.linear_num_key_heads, "heads", 2,
               "formal GDN: 16 key heads x 128 dim; tiny reuses QSA head count"),
        DimRow("linear_num_value_heads", f.linear_num_value_heads, "heads", 2,
               "formal GDN: 32 value heads x 128 dim; tiny reuses QSA head count"),
        DimRow("ngram_size", 3, "ngram", 4,
               "formal PLE n-gram kernel 3 over the engram table; tiny kernel 4"),
        DimRow("hc_count", f.hc_count, "(absent)", 0,
               "formal HyperConnection has 4 gated-residual streams; tiny has none"),
    ]


def module_checklist() -> list[dict[str, Any]]:
    """Which formal modules the tiny model keeps, and which it omits."""
    return [
        {"module": "token embedding", "tiny_attr": "emb", "present": True},
        {"module": "lm_head / output projection", "tiny_attr": "head", "present": True},
        {"module": "full-attention QSA (q/k/v/o)", "tiny_attr": "wq/wk/wv/wo", "present": True},
        {"module": "GDN linear attention (gate/beta/state)", "tiny_attr": "wg/wb, _gdn", "present": True},
        {"module": "MoE router / gate", "tiny_attr": "rut", "present": True},
        {"module": "MoE routed experts (up/down)", "tiny_attr": "mlp_in/mlp_out", "present": True},
        {"module": "PLE / engram n-gram table", "tiny_attr": "ple/ple_proj", "present": True},
        {"module": "shared expert branch", "tiny_attr": "—", "present": False},
        {"module": "HyperConnection gated-residual streams", "tiny_attr": "—", "present": False},
        {"module": "QSA indexer (retrieval) projections", "tiny_attr": "—", "present": False},
        {"module": "MTP drafter layer", "tiny_attr": "—", "present": False},
    ]


def scale_risks() -> list[dict[str, str]]:
    """Dimensions that, at formal size, reach a code path tiny never exercises."""
    return [
        {"dimension": "expert count 3 -> 256",
         "risk": "per-expert Python loop becomes FusedMoE grouped GEMM; expert "
                 "map / EP partition and routing capacity must be exercised"},
        {"dimension": "vocab 24 -> 248320",
         "risk": "embedding/lm_head become vocab-parallel tensors; logits "
                 "gather and partition must be checked at formal width"},
        {"dimension": "GQA heads 16 Q / 2 KV",
         "risk": "KV head repeat/interleave, RoPE partial-rotary on 256-dim "
                 "head; tiny has no KV/Q head separation"},
        {"dimension": "hidden 32 -> 2048, hc_count 4",
         "risk": "HC multi-stream combine/split and lowrank down/up weights; "
                 "tiny has no HC branch"},
        {"dimension": "layer mix 10 full / 30 linear",
         "risk": "per-layer dispatch on layer_type; PLE hook at layer 2; tiny "
                 "runs two homogeneous layers"},
        {"dimension": "intermediate 64 -> 512",
         "risk": "expert inner-width activation (squared ReLU) and grouped "
                 "GEMM N dimension; tiny inner is 2*hidden"},
        {"dimension": "shared expert",
         "risk": "shared expert gate + 3 projections, fused-shared-expert "
                 "decision; tiny omits the branch entirely"},
        {"dimension": "MTP drafter",
         "risk": "draft layer hidden/embedding projections, acceptance loop; "
                 "tiny has no speculative path"},
    ]


def audit() -> dict[str, Any]:
    rows = dimension_mapping()
    checklist = module_checklist()
    kept = [c for c in checklist if c["present"]]
    omitted = [c for c in checklist if not c["present"]]
    return {
        "dimensions": [r.__dict__ for r in rows],
        "module_checklist": checklist,
        "kept_modules": [c["module"] for c in kept],
        "omitted_modules": [c["module"] for c in omitted],
        "scale_risks": scale_risks(),
        "conclusion": (
            "Tiny keeps the residual composition, router, QSA, GDN and PLE "
            "gather but omits shared expert, HyperConnection, QSA indexer and "
            "MTP. Tiny passing does NOT imply a formal-model pass: it "
            "validates the maths of the retained paths only; every omitted "
            "module and every enlarged dimension above must be re-checked at "
            "formal shape before formal-model sign-off."
        ),
        "status": "CPU 已验证 (composition checklist); omitted modules 待真机",
    }
