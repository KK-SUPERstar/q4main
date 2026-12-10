"""B09: Tiny vs formal-model composition and dimension consistency."""
from __future__ import annotations

from acceptance.model.formal_config import FormalConfig
from acceptance.model.tiny_consistency import audit, dimension_mapping


def test_formal_baseline_values_match_mapping():
    f = FormalConfig.baseline()
    rows = {r.formal_field: r for r in dimension_mapping()}
    assert rows["num_hidden_layers"].formal_value == f.num_hidden_layers == 40
    assert rows["hidden_size"].formal_value == f.hidden_size == 2048
    assert rows["num_experts"].formal_value == f.num_experts == 256
    assert rows["vocab_size"].formal_value == f.vocab_size == 248320


def test_kept_modules_present_and_omitted_listed():
    report = audit()
    kept = set(report["kept_modules"])
    assert {"token embedding", "lm_head / output projection",
            "full-attention QSA (q/k/v/o)", "GDN linear attention (gate/beta/state)",
            "MoE router / gate", "MoE routed experts (up/down)",
            "PLE / engram n-gram table"} <= kept
    omitted = set(report["omitted_modules"])
    assert {"shared expert branch", "HyperConnection gated-residual streams",
            "QSA indexer (retrieval) projections",
            "MTP drafter layer"} <= omitted


def test_scale_risks_documented():
    report = audit()
    risks = report["scale_risks"]
    assert len(risks) >= 6
    for risk in risks:
        assert risk["dimension"] and risk["risk"]


def test_conclusion_states_tiny_is_not_formal_pass():
    report = audit()
    assert "NOT" in report["conclusion"].upper() or "does NOT" in report["conclusion"]
