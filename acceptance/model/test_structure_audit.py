"""B07/B08: formal-model structural audit (meta device, no weights loaded)."""
from __future__ import annotations

from acceptance.model.formal_config import (
    FormalConfig, cross_check_budget, run_seven_assertions, weights_bytes,
)
from acceptance.model.meta_audit import audit, optional_manifest_check
from acceptance.model.param_mapping import validate


def test_seven_structural_assertions_pass():
    records = run_seven_assertions()
    assert len(records) == 7
    failed = [r for r in records if not r["passed"]]
    assert not failed, failed


def test_param_mapping_is_complete():
    result = validate()
    assert result["passed"], result["missing"]
    assert result["rows"] >= 40


def test_meta_tensors_have_no_real_storage():
    report = audit()
    assert report["shape_ok"], report["meta_tensors"]
    for t in report["meta_tensors"]:
        assert t["is_meta"]
        assert t["device_type"] == "meta"
        assert t["real_storage_bytes"] == 0


def test_budget_cross_check_within_tolerance():
    cross = cross_check_budget()
    assert cross["within_tolerance"], cross
    # Cross-check against the known 33.074 GiB/card budget figure.
    assert abs(cross["budget_gib"] - 33.074) < 0.01, cross


def test_tp2_no_replicated_blow_up():
    report = audit()
    v = report["verdict"]
    # Real vLLM sharding: within gate, around the 33.074 GiB weight budget.
    assert v["normal_within_gate"]
    assert 32.0 <= v["normal_per_card_gib"] <= 34.5, v
    # Replicated-everything counterfactual must land above the gate.
    assert v["replicated_over_gate"]
    assert v["excess_replicated_gib"] > 0
    # Decisive conclusion string must be present and explicit.
    assert "by-dimension" in v["conclusion"]
    assert "tiny" in v["conclusion"]


def test_normal_weight_bytes_match_budget_components():
    cfg = FormalConfig.baseline()
    mine = weights_bytes(cfg, tp=2)
    cross = cross_check_budget(cfg)
    assert abs(mine["total_gib"] - cross["budget_gib"]) <= 0.05


def test_optional_manifest_check_is_offline_safe():
    # Absence of the checkpoint manifest must not fail the suite; it is 待真机.
    result = optional_manifest_check("/public/home/ac9nhstknb/qwen4_vllm/"
                                     "model_qwen4_exp/model.safetensors.index.json")
    assert result["status"] in {"待真机", "仿真已验证"}
