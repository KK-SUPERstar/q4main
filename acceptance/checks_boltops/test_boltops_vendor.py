"""Static checks for the vendored BoltOPs copy (no torch/GPU required)."""

import os
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
VENDOR = REPO / "third_party" / "boltops"


def test_vendor_layout_and_license():
    assert VENDOR.is_dir(), VENDOR
    assert (VENDOR / "LICENSE").is_file()
    assert (VENDOR / "VENDOR.md").is_file()
    assert (VENDOR / "boltops" / "fused_moe" / "__init__.py").is_file()


def test_no_scm_or_cache_artifacts():
    for root, dirs, _files in os.walk(VENDOR):
        for d in dirs:
            assert d not in (".git", "__pycache__", ".triton", ".pytest_cache")


def test_fused_experts_exposed():
    src = (VENDOR / "boltops" / "fused_moe" / "__init__.py").read_text()
    assert "def fused_experts(" in src
    for flag in (
        "use_fp8_w8a8", "use_int8_w8a8", "use_int8_w8a16",
        "use_int4_w4a16", "use_int4_w4a8", "per_channel_quant",
        "global_num_experts", "expert_map", "w1_scale", "w2_scale",
        "block_shape",
    ):
        assert flag in src, flag


def test_gdn_four_ops_exposed():
    src = (VENDOR / "boltops" / "fla" / "gdn" / "__init__.py").read_text()
    for name in (
        "fused_recurrent_gated_delta_rule_packed_decode",
        "chunk_fwd_o",
        "recompute_w_u_fwd",
        "gdn_qkvzba_split",
    ):
        assert name in src, name
