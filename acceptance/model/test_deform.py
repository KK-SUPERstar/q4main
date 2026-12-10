"""B11: deformation tests (TP, batch, cache, prefill/decode)."""
from __future__ import annotations

from acceptance.model.deform import run_all


def test_all_deformations_equivalent():
    report = run_all()
    assert report["all_equivalent"], report["deformations"]
    for d in report["deformations"]:
        assert d["verdict"] == "equivalent", d


def test_deformation_declaration_is_random_weight():
    report = run_all()
    assert "待真机" in report["declaration"]
