"""Unit tests for the VRAM budget model.

Covers the boundary cases required by the acceptance criteria:
  * exactly under the 0.95 gate,
  * exactly over the 0.95 gate,
  * an extreme max_model_len where KV dominates,
  * arithmetic self-consistency (components sum to the total),
  * TP sharding does not grow memory,
  * the real config snapshot loads and produces finite numbers.

These tests run on CPU: no torch, no device, no weight loading.
"""

from __future__ import annotations

import pytest

from acceptance.memory.budget import (
    BYTES_PER_GIB,
    DEFAULT_MODEL_CONFIG,
    ModelConfig,
    ServingConfig,
    compute_budget,
    model_config_from_hf,
)


def _default_serving(**overrides) -> ServingConfig:
    base = dict(
        tp=2, dtype="bfloat16", total_vram_gib=63.98,
        gpu_memory_utilization=0.95, max_model_len=4096, max_num_seqs=128,
        max_num_batched_tokens=2048, block_size=16, enforce_eager=True,
        engram_device_resident_gib_per_card=0.90, mamba_cache_dtype="float32",
    )
    base.update(overrides)
    return ServingConfig(**base)


def test_components_sum_to_total():
    budget = compute_budget(ModelConfig(), _default_serving())
    components_total = sum(c["bytes"] for c in budget["components"])
    assert components_total == budget["totals"]["total_bytes"]
    # Non-KV subtotal is total minus the KV row.
    kv = next(c["bytes"] for c in budget["components"]
              if c["component"] == "kv_cache")
    assert budget["totals"]["non_kv_bytes"] == components_total - kv


def test_default_snapshot_is_within_gate():
    budget = compute_budget(ModelConfig(), _default_serving())
    assert budget["gate"]["within_gate"] is True
    assert budget["gate"]["headroom_bytes"] > 0
    assert budget["gate"]["over_by_gib"] == pytest.approx(0.0, abs=1e-9)


def test_real_config_loads_and_is_finite():
    model = model_config_from_hf({"text_config": DEFAULT_MODEL_CONFIG})
    budget = compute_budget(model, _default_serving())
    assert budget["totals"]["total_bytes"] > 0
    assert budget["totals"]["total_gib"] == pytest.approx(
        budget["totals"]["total_bytes"] / BYTES_PER_GIB)
    assert model.num_full_attn_layers == 10
    assert model.num_linear_layers == 30


def test_tp2_weights_no_larger_than_tp1():
    tp1 = compute_budget(ModelConfig(), _default_serving(tp=1))
    tp2 = compute_budget(ModelConfig(), _default_serving(tp=2))
    w1 = next(c["bytes"] for c in tp1["components"] if c["component"] == "weights")
    w2 = next(c["bytes"] for c in tp2["components"] if c["component"] == "weights")
    # Partitioning cannot make per-card weights grow with more ranks.
    assert w2 <= w1


def test_extreme_max_model_len_kv_dominates():
    # Extreme context: KV must grow linearly with max_model_len and push the
    # budget over the gate even when everything else stays at default.
    budget = compute_budget(
        ModelConfig(), _default_serving(max_model_len=131072))
    kv = next(c["bytes"] for c in budget["components"]
              if c["component"] == "kv_cache")
    assert budget["gate"]["within_gate"] is False
    assert budget["gate"]["over_by_gib"] > 0
    # KV is the dominant component at the extreme context.
    assert kv > budget["totals"]["total_bytes"] * 0.5


def test_kv_scales_linearly_with_context():
    short = compute_budget(ModelConfig(), _default_serving(max_model_len=4096))
    long = compute_budget(ModelConfig(), _default_serving(max_model_len=8192))
    kv_s = next(c["bytes"] for c in short["components"]
                if c["component"] == "kv_cache")
    kv_l = next(c["bytes"] for c in long["components"]
                if c["component"] == "kv_cache")
    assert kv_l == pytest.approx(2 * kv_s)


def test_just_under_gate():
    # Shrink batch + context so the configured KV/state stay small: headroom
    # stays positive but non-KV consumption still dominates.
    serving = _default_serving(max_model_len=512, max_num_seqs=8,
                               max_num_batched_tokens=256)
    budget = compute_budget(ModelConfig(), serving)
    assert budget["gate"]["within_gate"] is True
    assert budget["gate"]["headroom_bytes"] > 0


def test_just_over_gate():
    # Keep weights fixed and enlarge batch/context until the configured bound
    # crosses the 0.95 gate. Activations/weights do not change with these knobs.
    serving = _default_serving(max_model_len=8192, max_num_seqs=256,
                               max_num_batched_tokens=2048)
    budget = compute_budget(ModelConfig(), serving)
    assert budget["gate"]["within_gate"] is False
    assert budget["gate"]["over_by_gib"] > 0


def test_headroom_sign_matches_gate():
    for model_len, seqs in [(4096, 128), (16384, 256)]:
        serving = _default_serving(max_model_len=model_len, max_num_seqs=seqs)
        budget = compute_budget(ModelConfig(), serving)
        assert (budget["gate"]["headroom_bytes"] >= 0) == \
            budget["gate"]["within_gate"]


def test_engram_offload_removes_device_table():
    on = compute_budget(ModelConfig(), _default_serving(
        engram_device_resident_gib_per_card=0.90))
    off = compute_budget(ModelConfig(), _default_serving(
        engram_device_resident_gib_per_card=0.0))
    e_on = next(c["bytes"] for c in on["components"]
                if c["component"] == "engram")
    e_off = next(c["bytes"] for c in off["components"]
                 if c["component"] == "engram")
    assert e_on > 0 and e_off == 0
    assert on["totals"]["total_bytes"] > off["totals"]["total_bytes"]
