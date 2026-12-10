"""Dispatch wiring tests for the BoltOPs backend (default OFF).

Hard requirements:
  * No env switch -> the original vllm_fl path resolves; BoltOPs is not
    imported and the target never references boltops.
  * Q4_MOE_BACKEND=boltops -> resolve to the BoltOPs implementation.
"""

import sys

import pytest

from q4runtime import boltops_dispatch as bd

ENV = bd.ENV_VAR
GDN_OPS = (
    "fused_recurrent_gated_delta_rule_packed_decode",
    "chunk_fwd_o",
    "recompute_w_u_fwd",
    "gdn_qkvzba_split",
)


def test_default_resolves_to_original_backend():
    """Assertion 1 (default OFF): unset/blank env -> original backend."""
    for op in ("fused_moe", *GDN_OPS):
        impl = bd.resolve(op, env={})
        assert impl.backend == bd.DEFAULT_BACKEND
        assert impl.module is None
        assert not impl.is_boltops
        assert "boltops" not in impl.target
    # is_boltops_active must be False without the explicit switch.
    assert not bd.is_boltops_active(env={})
    assert not bd.is_boltops_active(env={ENV: ""})
    assert not bd.is_boltops_active(env={ENV: "  default  "})


def test_default_does_not_import_boltops():
    """Resolving the default path must not pull the boltops module in."""
    for op in ("fused_moe", *GDN_OPS):
        bd.resolve(op, env={})
    assert "boltops" not in sys.modules


def test_explicit_boltops_resolves():
    """Assertion 2 (explicit ON): Q4_MOE_BACKEND=boltops -> BoltOPs."""
    impl = bd.resolve("fused_moe", env={ENV: bd.BOLTOPS_BACKEND})
    assert impl.is_boltops
    assert impl.module == "boltops"
    assert impl.target == "boltops.fused_experts"
    assert bd.is_boltops_active(env={ENV: bd.BOLTOPS_BACKEND})


def test_explicit_boltops_gdn_ops_resolve():
    expected = {
        "fused_recurrent_gated_delta_rule_packed_decode":
            "boltops.fla.gdn.fused_recurrent_gated_delta_rule_packed_decode",
        "chunk_fwd_o": "boltops.fla.gdn.chunk_fwd_o",
        "recompute_w_u_fwd": "boltops.fla.gdn.recompute_w_u_fwd",
        "gdn_qkvzba_split": "boltops.fla.gdn.gdn_qkvzba_split",
    }
    for op, target in expected.items():
        impl = bd.resolve(op, env={ENV: bd.BOLTOPS_BACKEND})
        assert impl.is_boltops
        assert impl.target == target


def test_unknown_backend_fails_closed():
    """An unknown explicit backend must raise, not fall back silently."""
    with pytest.raises(ValueError):
        bd.resolve("fused_moe", env={ENV: "nvidia"})


def test_unregistered_op_raises():
    with pytest.raises(KeyError):
        bd.resolve("does_not_exist", env={})


def test_registered_ops_complete():
    assert set(bd.list_ops()) == {"fused_moe", *GDN_OPS}
