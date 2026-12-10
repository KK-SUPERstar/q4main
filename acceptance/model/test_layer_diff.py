"""B10: per-layer random-weight diff between the two CPU implementations."""
from __future__ import annotations

from acceptance.model.diff_ref import run_formal_op_diff, run_layer_diff


def test_tiny_layer_diff_all_within_tolerance():
    report = run_layer_diff()
    assert report["all_within"], report
    for layer in report["layers"]:
        assert layer["within"], layer
    assert report["logits"]["within"], report["logits"]


def test_first_over_tolerance_layer_is_none_or_recorded():
    report = run_layer_diff()
    # If a layer exceeds tolerance, it must be identified with its error.
    if report["first_over_tolerance_layer"] is not None:
        li = report["first_over_tolerance_layer"]
        assert report["layers"][li]["max_abs"] > 0
    else:
        assert report["all_within"]


def test_formal_width_operator_equivalence():
    report = run_formal_op_diff()
    assert report["all_within"], report
    for op in report["operators"]:
        assert op["within"], op


def test_diff_declares_random_weight_only():
    report = run_layer_diff()
    assert "NOT" in report["declaration"].upper()
