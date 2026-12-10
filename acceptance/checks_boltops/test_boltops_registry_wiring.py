"""Registry-gate wiring tests for the BoltOPs backend.

Constraint added by the B01 wiring: the unified opt_registry gate overrides the
env switch. All tests run on CPU; no boltops kernel and no GPU/DCU is touched.
"""
from types import SimpleNamespace

from q4runtime import boltops_dispatch as bd

ENV = bd.ENV_VAR


def _res(enabled: bool) -> dict:
    return {"b01.boltops_moe": SimpleNamespace(enabled=enabled),
            "b01.boltops_gdn": SimpleNamespace(enabled=enabled)}


def test_registry_off_blocks_env_boltops_moe():
    bd.gate_warnings.clear()
    impl = bd.resolve("fused_moe", env={ENV: bd.BOLTOPS_BACKEND},
                      registry_res=_res(False))
    assert not impl.is_boltops
    assert impl.module is None
    assert "boltops" not in impl.target
    assert any("b01.boltops_moe" in w for w in bd.gate_warnings)


def test_registry_off_blocks_env_boltops_gdn():
    bd.gate_warnings.clear()
    gdn_ops = (
        "fused_recurrent_gated_delta_rule_packed_decode",
        "chunk_fwd_o", "recompute_w_u_fwd", "gdn_qkvzba_split",
    )
    for op in gdn_ops:
        impl = bd.resolve(op, env={ENV: bd.BOLTOPS_BACKEND}, registry_res=_res(False))
        assert not impl.is_boltops, op
    assert bd.gate_warnings


def test_registry_on_allows_env_boltops():
    impl = bd.resolve("fused_moe", env={ENV: bd.BOLTOPS_BACKEND},
                      registry_res=_res(True))
    assert impl.is_boltops
    assert impl.target == "boltops.fused_experts"


def test_env_default_still_origin_when_registry_off():
    impl = bd.resolve("fused_moe", env={}, registry_res=_res(False))
    assert impl.backend == bd.DEFAULT_BACKEND
    assert impl.module is None


def test_unknown_env_fails_closed_even_if_registry_on():
    import pytest
    with pytest.raises(ValueError):
        bd.resolve("fused_moe", env={ENV: "nvidia"}, registry_res=_res(True))


def test_no_registry_state_preserves_legacy_env_only():
    # Boot not consulted: legacy selector behaviour (env only) is kept so the
    # standalone selector unit tests are not coupled to boot ordering.
    impl = bd.resolve("fused_moe", env={ENV: bd.BOLTOPS_BACKEND}, registry_res=None)
    assert impl.is_boltops


def test_op_to_fid_map_complete():
    assert set(bd.OP_FID) == set(bd.list_ops())
    for fid in bd.OP_FID.values():
        assert fid.startswith("b01.boltops_")
