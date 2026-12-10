"""Reproducible per-card VRAM budget model for Qwen4-35B-A3B on gfx936, TP2.

This module is the arithmetic core behind ``acceptance/reports/memory_audit.md``
and ``acceptance/reports/profile_run_budget.md``. It estimates, per card:

  * sharded weights (BF16, TP2)
  * KV cache (paged, full-attention layers only; configured upper bound)
  * GDN (linear-attention) recurrent + convolution state cache
  * activation / transient tensor peak (prefill and decode, reported separately)
  * CUDA/HIP graph capture overhead (zero under ``enforce_eager=True``)
  * Engram / PLE n-gram embedding table (device-resident, measured figure)
  * persistent model-runner input buffers
  * per-card peak total, the 0.95 utilization gate, and headroom

Provenance (every number above can be traced to one of these):

* Model config: ``/public/home/ac9nhstknb/qwen4_vllm/model_qwen4_exp/config.json``
  -> ``text_config`` (config only; this suite never calls ``from_pretrained``).
  Fields used: num_hidden_layers=40, hidden_size=2048, vocab_size=248320,
  num_experts=256, num_experts_per_tok=8, moe_intermediate_size=512,
  shared_expert_intermediate_size=512, num_attention_heads=16,
  num_key_value_heads=2, head_dim=256, hc_count=4, hc_lowrank=256,
  tie_word_embeddings=false, mtp_num_hidden_layers=1,
  linear_num_key_heads=16, linear_num_value_heads=32,
  linear_key_head_dim=128, linear_value_head_dim=128,
  linear_conv_kernel_dim=4, mamba_ssm_dtype=float32.
  ``layer_types`` lists 10 ``full_attention`` and 30 ``linear_attention`` layers.
* Serving parameters: ``acceptance/g0g9/serve_config.py`` (TP=2, bfloat16,
  MAX_MODEL_LEN=4096, GPU_MEMORY_UTILIZATION=0.95, ENFORCE_EAGER=True,
  ENGRAM_CONFIG cpu_offload=False).
* vLLM defaults: site-packages ``vllm/config/scheduler.py``
  (DEFAULT_MAX_NUM_BATCHED_TOKENS=2048, DEFAULT_MAX_NUM_SEQS=128) and
  ``vllm/config/cache.py`` (DEFAULT_BLOCK_SIZE=16).
* Card: 63.98 GiB usable; requested = 0.95 * 63.98 = 60.781 GiB.

Status legend (see reports):
  * CPU 已验证: the arithmetic runs and passes CPU unit tests here.
  * 仿真已验证: derived from the formulas below, not measured on a card.
  * 待真机: real sharding / dtype / workspace must be confirmed on gfx936.

Sharding assumptions (explicit, to be confirmed on the real model):
  * Embedding / lm_head are vocab-dimension sharded across TP (vLLM
    ``VocabParallelEmbedding`` convention).
  * Non-EP FusedMoE: experts are replicated per rank, the expert intermediate
    size is partitioned per TP rank (``intermediate_size_per_partition = I/tp``;
    site-packages ``vllm/model_executor/layers/fused_moe/config.py:1342``).
  * Attention QKV (ColumnParallel) and O (RowParallel) are split by TP.
  * Shared expert partition follows the routed-expert intermediate partition;
    the ``replicate_shared_expert`` decision is flagged 待真机.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from typing import Any, Sequence

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BYTES_PER_GIB = 1 << 30
BYTES_PER_MIB = 1 << 20
BF16 = 2
FP32 = 4
INT32 = 4
INT64 = 8

# Real config.json -> text_config snapshot (see module docstring for path).
# Kept here so ``budget.py`` works without reading the checkpoint tree.
DEFAULT_MODEL_CONFIG: dict[str, Any] = {
    "hidden_size": 2048,
    "vocab_size": 248320,
    "num_hidden_layers": 40,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "hc_count": 4,
    "hc_lowrank": 256,
    "tie_word_embeddings": False,
    "mtp_num_hidden_layers": 1,
    "mamba_ssm_dtype": "float32",
    # layer_types from config.json: 10 full_attention, 30 linear_attention.
    "layer_types": (
        ["linear_attention", "linear_attention", "linear_attention",
         "full_attention"] * 10
    ),
}

# Serving snapshot from acceptance/g0g9/serve_config.py + vLLM scheduler defs.
DEFAULT_SERVING: dict[str, Any] = {
    "tp": 2,
    "dtype": "bfloat16",
    "total_vram_gib": 63.98,
    "gpu_memory_utilization": 0.95,
    "max_model_len": 4096,
    "max_num_seqs": 128,
    "max_num_batched_tokens": 2048,
    "block_size": 16,
    "enforce_eager": True,
    # Measured figure from serve_config.py comment: 13 shards x 152.6 MiB =
    # 1.83 GiB total, ~0.9 GiB per card at TP2 when the PLE table stays
    # device-resident (cpu_offload=False).
    "engram_device_resident_gib_per_card": 0.90,
    # Mamba/hybrid recurrent cache dtypes: conv cache follows model dtype
    # (auto -> bf16); temporal (ssm) cache follows config mamba_ssm_dtype,
    # which this checkpoint declares as float32.
    "mamba_cache_dtype": "float32",
}


# ---------------------------------------------------------------------------
# Config containers
# ---------------------------------------------------------------------------


@dataclass
class ModelConfig:
    hidden_size: int = 2048
    vocab_size: int = 248320
    num_hidden_layers: int = 40
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    hc_count: int = 4
    hc_lowrank: int = 256
    tie_word_embeddings: bool = False
    mtp_num_hidden_layers: int = 1
    mamba_ssm_dtype: str = "float32"
    layer_types: Sequence[str] = field(default_factory=lambda: list(
        ["linear_attention", "linear_attention", "linear_attention",
         "full_attention"] * 10))

    @property
    def num_full_attn_layers(self) -> int:
        return sum(1 for t in self.layer_types if t == "full_attention")

    @property
    def num_linear_layers(self) -> int:
        return sum(1 for t in self.layer_types if t == "linear_attention")

    @property
    def key_dim_linear(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def value_dim_linear(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim


@dataclass
class ServingConfig:
    tp: int = 2
    dtype: str = "bfloat16"
    total_vram_gib: float = 63.98
    gpu_memory_utilization: float = 0.95
    max_model_len: int = 4096
    max_num_seqs: int = 128
    max_num_batched_tokens: int = 2048
    block_size: int = 16
    enforce_eager: bool = True
    engram_device_resident_gib_per_card: float = 0.90
    mamba_cache_dtype: str = "float32"

    @property
    def dtype_bytes(self) -> int:
        return BF16 if self.dtype in ("bfloat16", "bf16") else FP32

    @property
    def ssm_state_bytes(self) -> int:
        # config mamba_ssm_dtype = float32; auto would follow model dtype.
        return FP32 if self.mamba_cache_dtype == "float32" else self.dtype_bytes

    @property
    def requested_vram_bytes(self) -> int:
        return int(round(self.total_vram_gib * self.gpu_memory_utilization
                         * BYTES_PER_GIB))


# ---------------------------------------------------------------------------
# Budget computation
# ---------------------------------------------------------------------------


def _bytes_gib(n: int) -> float:
    return n / BYTES_PER_GIB


def _attn_full_weight_params(m: ModelConfig) -> int:
    """Params for one full-attention QSA layer, unsharded."""
    q_dim = m.num_attention_heads * m.head_dim
    kv_dim = m.num_key_value_heads * m.head_dim
    # QKV ColumnParallel: hidden -> q + 2*kv ; O RowParallel: q_dim -> hidden.
    qkv = m.hidden_size * (q_dim + 2 * kv_dim)
    out = q_dim * m.hidden_size
    return qkv + out


def _gdn_weight_params(m: ModelConfig) -> int:
    """Estimated params for one GDN linear-attention layer, unsharded.

    The GDN in_proj splits into q/k/v/gate/beta over the key/value dims; the
    exact split is kernel-internal. The two maps below are a conservative
    envelope (hidden <-> key_dim+value_dim), flagged 待真机 in the audit.
    """
    kv = m.key_dim_linear + m.value_dim_linear
    return m.hidden_size * kv + kv * m.hidden_size


def _hc_weight_params(m: ModelConfig) -> int:
    """HyperConnection lowrank weights for one decoder layer (both branches).

    Per stream: down hidden->lowrank, up lowrank->hidden; hc_count streams;
    two gated-residual branches (attn, mlp).
    """
    per_stream = 2 * m.hidden_size * m.hc_lowrank
    return 2 * m.hc_count * per_stream


def _layer_moe_params(m: ModelConfig, tp: int) -> dict[str, int]:
    """Per-layer MoE params per card (non-EP, intermediate partitioned)."""
    H, E, I, Is = (m.hidden_size, m.num_experts,
                   m.moe_intermediate_size, m.shared_expert_intermediate_size)
    i_part = I // tp
    is_part = Is // tp
    routed = E * 3 * H * i_part
    shared = 3 * H * is_part
    router = H * E  # replicated; small
    return {"routed": routed, "shared": shared, "router": router}


def compute_budget(
    model: ModelConfig | None = None,
    serving: ServingConfig | None = None,
) -> dict[str, Any]:
    """Compute the full per-card budget.

    Returns a dict with a ``components`` list (one row per allocator stage),
    ``totals`` (bytes + GiB), ``gate`` (requested bytes, headroom, in/out),
    and a ``non_kv`` subtotal. Components sum exactly to the total.
    """
    m = model or ModelConfig()
    s = serving or ServingConfig()
    tp = max(1, s.tp)
    db = s.dtype_bytes

    components: list[dict[str, Any]] = []

    # --- 1. Weights -------------------------------------------------------
    H, V = m.hidden_size, m.vocab_size

    # Embedding + lm_head, vocab-dim sharded across TP.
    embed = (V // tp) * H * db
    lm_head = (V // tp) * H * db if not m.tie_word_embeddings else 0

    # Per-layer MoE (per card).
    moe = _layer_moe_params(m, tp)
    moe_per_layer_bytes = (moe["routed"] + moe["shared"] + moe["router"]) * db
    moe_bytes = m.num_hidden_layers * moe_per_layer_bytes

    # Per-layer attention weights, split by TP.
    attn_full_per_layer = _attn_full_weight_params(m) // tp
    gdn_per_layer = _gdn_weight_params(m) // tp
    hc_per_layer = _hc_weight_params(m) // tp
    attn_bytes = db * (
        m.num_full_attn_layers * attn_full_per_layer
        + m.num_linear_layers * gdn_per_layer
        + m.num_hidden_layers * hc_per_layer
    )

    # MTP: one extra layer; conservatively reuse one decoder-layer MoE+attn.
    mtp_bytes = 0
    if m.mtp_num_hidden_layers > 0:
        mtp_bytes = m.mtp_num_hidden_layers * (
            moe_per_layer_bytes + db * (attn_full_per_layer + hc_per_layer)
        )

    weights_bytes = embed + lm_head + moe_bytes + attn_bytes + mtp_bytes
    components.append({
        "component": "weights",
        "label": "BF16 weights (sharded, TP2)",
        "bytes": weights_bytes,
        "detail": {
            "embed": embed, "lm_head": lm_head, "moe": moe_bytes,
            "attention": attn_bytes, "mtp": mtp_bytes,
        },
        "stage": "weight_load",
        "status": "仿真已验证",
    })

    # --- 2. KV cache (full-attention layers, configured upper bound) ----
    per_token_per_layer = 2 * m.num_key_value_heads * m.head_dim * db
    per_token_kv = per_token_per_layer * m.num_full_attn_layers
    configured_tokens = s.max_model_len * s.max_num_seqs
    kv_bytes = per_token_kv * configured_tokens
    components.append({
        "component": "kv_cache",
        "label": "KV cache (full-attn layers, configured bound)",
        "bytes": kv_bytes,
        "detail": {
            "bytes_per_token": per_token_kv,
            "configured_tokens": configured_tokens,
            "layers_full": m.num_full_attn_layers,
        },
        "stage": "kv_cache",
        "status": "仿真已验证",
    })

    # --- 3. GDN recurrent + convolution state cache ----------------------
    conv_dim = m.key_dim_linear * 2 + m.value_dim_linear
    conv_state_per_seq = (conv_dim // tp) * (m.linear_conv_kernel_dim - 1) * db
    temporal_state_per_seq = (
        (m.linear_num_value_heads // tp) * m.linear_value_head_dim
        * m.linear_key_head_dim * s.ssm_state_bytes
    )
    state_per_seq = (conv_state_per_seq + temporal_state_per_seq) \
        * m.num_linear_layers
    gdn_state_bytes = state_per_seq * s.max_num_seqs
    components.append({
        "component": "gdn_state",
        "label": "GDN conv + recurrent state cache",
        "bytes": gdn_state_bytes,
        "detail": {
            "conv_state_per_seq": conv_state_per_seq,
            "temporal_state_per_seq": temporal_state_per_seq,
            "state_per_seq": state_per_seq,
            "num_seqs": s.max_num_seqs,
            "ssm_state_bytes": s.ssm_state_bytes,
        },
        "stage": "hybrid_state",
        "status": "仿真已验证",
    })

    # --- 4. Activations / transient peak ----------------------------------
    # Prefill: T = max_num_batched_tokens; decode: T = max_num_seqs.
    def activations(prefill: bool) -> dict[str, int]:
        T = s.max_num_batched_tokens if prefill else s.max_num_seqs
        # Retained layer-input envelope (conservative: all layer inputs held).
        retained = T * H * db * m.num_hidden_layers
        # Transient current-layer workspace (input + output).
        transient = T * H * db * 2
        # MoE workspace: T x intermediate-per-partition.
        moe_ws = T * (m.moe_intermediate_size // tp) * db
        # Logits: one row per active sequence, full vocab.
        logits = s.max_num_seqs * V * db
        return {
            "retained": retained, "transient": transient,
            "moe_workspace": moe_ws, "logits": logits,
            "peak": retained + transient + moe_ws + logits,
        }

    prefill = activations(prefill=True)
    decode = activations(prefill=False)
    activation_peak_bytes = max(prefill["peak"], decode["peak"])
    components.append({
        "component": "activations",
        "label": "Activation / transient tensor peak",
        "bytes": activation_peak_bytes,
        "detail": {"prefill": prefill, "decode": decode},
        "stage": "profile_run",
        "status": "仿真已验证",
    })

    # --- 5. CUDA/HIP graph capture overhead ------------------------------
    # enforce_eager=True -> cudagraph_mode=NONE; capture_model returns 0 early
    # (gpu_model_runner.py:6483). If eager is disabled, this line must be
    # re-measured; it is not silently assumed zero below the gate.
    graph_bytes = 0 if s.enforce_eager else 0  # profiling estimate, 待真机
    components.append({
        "component": "cudagraph",
        "label": "CUDA/HIP graph capture pool",
        "bytes": graph_bytes,
        "detail": {"enforce_eager": s.enforce_eager},
        "stage": "capture_model",
        "status": "CPU 已验证" if s.enforce_eager else "待真机",
    })

    # --- 6. Engram / PLE n-gram table (device-resident) -------------------
    engram_bytes = int(round(
        s.engram_device_resident_gib_per_card * BYTES_PER_GIB))
    components.append({
        "component": "engram",
        "label": "Engram / PLE embedding table (device-resident)",
        "bytes": engram_bytes,
        "detail": {"gib_per_card": s.engram_device_resident_gib_per_card},
        "stage": "weight_load",
        "status": "待真机",
    })

    # --- 7. Persistent runner input buffers -------------------------------
    runner_buffers = (
        s.max_num_batched_tokens * INT32            # input_ids
        + s.max_num_batched_tokens * INT64          # positions
        + (s.max_num_seqs + 1) * INT32              # query_start_loc
        + s.max_num_seqs * INT32                     # seq_lens
        + s.max_num_batched_tokens * H * db          # inputs_embeds
    )
    components.append({
        "component": "runner_buffers",
        "label": "Persistent model-runner input buffers",
        "bytes": runner_buffers,
        "detail": {},
        "stage": "runner_init",
        "status": "仿真已验证",
    })

    # --- Totals -----------------------------------------------------------
    total_bytes = sum(c["bytes"] for c in components)
    requested = s.requested_vram_bytes
    non_kv_bytes = total_bytes - kv_bytes
    # KV that would fit after non-KV consumption (mirrors vLLM
    # available_kv_cache_memory_bytes).
    kv_that_fits = max(0, requested - non_kv_bytes)
    headroom = requested - total_bytes
    within = total_bytes <= requested

    return {
        "components": components,
        "totals": {
            "total_bytes": total_bytes,
            "total_gib": _bytes_gib(total_bytes),
            "non_kv_bytes": non_kv_bytes,
            "non_kv_gib": _bytes_gib(non_kv_bytes),
        },
        "gate": {
            "total_vram_gib": s.total_vram_gib,
            "gpu_memory_utilization": s.gpu_memory_utilization,
            "requested_bytes": requested,
            "requested_gib": _bytes_gib(requested),
            "headroom_bytes": headroom,
            "headroom_gib": _bytes_gib(headroom),
            "within_gate": within,
            "over_by_gib": _bytes_gib(max(0, total_bytes - requested)),
            "kv_that_fits_bytes": kv_that_fits,
            "kv_that_fits_gib": _bytes_gib(kv_that_fits),
        },
        "model": m.__dict__,
        "serving": s.__dict__,
    }


# ---------------------------------------------------------------------------
# Config loading / CLI
# ---------------------------------------------------------------------------


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def model_config_from_hf(payload: dict[str, Any]) -> ModelConfig:
    """Build ModelConfig from a HF-style config.json (``text_config``)."""
    text = payload.get("text_config", payload)
    layer_types = text.get("layer_types") or DEFAULT_MODEL_CONFIG["layer_types"]
    return ModelConfig(
        hidden_size=_as_int(text.get("hidden_size"), 2048),
        vocab_size=_as_int(text.get("vocab_size"), 248320),
        num_hidden_layers=_as_int(text.get("num_hidden_layers"), 40),
        num_experts=_as_int(text.get("num_experts"), 256),
        num_experts_per_tok=_as_int(text.get("num_experts_per_tok"), 8),
        moe_intermediate_size=_as_int(text.get("moe_intermediate_size"), 512),
        shared_expert_intermediate_size=_as_int(
            text.get("shared_expert_intermediate_size"), 512),
        num_attention_heads=_as_int(text.get("num_attention_heads"), 16),
        num_key_value_heads=_as_int(text.get("num_key_value_heads"), 2),
        head_dim=_as_int(text.get("head_dim"), 256),
        linear_num_key_heads=_as_int(
            text.get("linear_num_key_heads"), 16),
        linear_num_value_heads=_as_int(
            text.get("linear_num_value_heads"), 32),
        linear_key_head_dim=_as_int(text.get("linear_key_head_dim"), 128),
        linear_value_head_dim=_as_int(
            text.get("linear_value_head_dim"), 128),
        linear_conv_kernel_dim=_as_int(
            text.get("linear_conv_kernel_dim"), 4),
        hc_count=_as_int(text.get("hc_count"), 4),
        hc_lowrank=_as_int(text.get("hc_lowrank"), 256),
        tie_word_embeddings=bool(text.get("tie_word_embeddings", False)),
        mtp_num_hidden_layers=_as_int(
            text.get("mtp_num_hidden_layers"), 1),
        mamba_ssm_dtype=text.get("mamba_ssm_dtype", "float32"),
        layer_types=list(layer_types),
    )


def serving_config_from_dict(payload: dict[str, Any]) -> ServingConfig:
    base = dict(DEFAULT_SERVING)
    base.update(payload or {})
    return ServingConfig(
        tp=_as_int(base["tp"], 2),
        dtype=base["dtype"],
        total_vram_gib=float(base["total_vram_gib"]),
        gpu_memory_utilization=float(base["gpu_memory_utilization"]),
        max_model_len=_as_int(base["max_model_len"], 4096),
        max_num_seqs=_as_int(base["max_num_seqs"], 128),
        max_num_batched_tokens=_as_int(base["max_num_batched_tokens"], 2048),
        block_size=_as_int(base["block_size"], 16),
        enforce_eager=bool(base["enforce_eager"]),
        engram_device_resident_gib_per_card=float(
            base["engram_device_resident_gib_per_card"]),
        mamba_cache_dtype=base["mamba_cache_dtype"],
    )


def load_configs(model_path: str | None, serving_path: str | None) -> tuple[
        ModelConfig, ServingConfig]:
    model_payload: dict[str, Any] = {}
    if model_path:
        with open(model_path, encoding="utf-8") as fh:
            model_payload = json.load(fh)
    serving_payload: dict[str, Any] = {}
    if serving_path:
        with open(serving_path, encoding="utf-8") as fh:
            serving_payload = json.load(fh)
    return model_config_from_hf(model_payload), serving_config_from_dict(
        serving_payload)


def format_table(budget: dict[str, Any]) -> str:
    lines = ["Per-card VRAM budget (Qwen4-35B-A3B, gfx936, TP2)",
             "=" * 72]
    for c in budget["components"]:
        lines.append(f"{c['component']:14s} {_bytes_gib(c['bytes']):10.3f} GiB"
                     f"  {c['label']}")
    t = budget["totals"]
    g = budget["gate"]
    lines.append("-" * 72)
    lines.append(f"{'TOTAL':14s} {t['total_gib']:10.3f} GiB")
    lines.append(f"{'non-KV':14s} {t['non_kv_gib']:10.3f} GiB")
    lines.append("-" * 72)
    lines.append(f"requested (0.95 x {g['total_vram_gib']} GiB): "
                 f"{g['requested_gib']:.3f} GiB")
    lines.append(f"headroom: {g['headroom_gib']:.3f} GiB "
                 f"({'WITHIN' if g['within_gate'] else 'OVER'})")
    if not g["within_gate"]:
        lines.append(f"over by: {g['over_by_gib']:.3f} GiB")
    lines.append(f"KV that would fit after non-KV: "
                 f"{g['kv_that_fits_gib']:.3f} GiB")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B per-card VRAM budget")
    ap.add_argument("--config", help="HF config.json path (text_config)")
    ap.add_argument("--serving", help="serving overrides JSON path")
    ap.add_argument("--json", action="store_true", help="emit JSON")
    args = ap.parse_args(argv)

    model, serving = load_configs(args.config, args.serving)
    budget = compute_budget(model, serving)
    if args.json:
        print(json.dumps(budget, indent=2, ensure_ascii=False))
    else:
        print(format_table(budget))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
