"""BoltOPs backend selection for the q4 MoE / GDN dispatch (DEFAULT OFF).

Production chain (read-only reference, this repo does not reshape it):

  qwen4_vllm/vendor_patches/vllm_fl/ops/fused_moe/fused_moe.py
    -> vllm_fl.dispatch.CachedOp -> vllm_fl.dispatch registry / policy

This module lives in q4main because the vLLM plugin is not ours to reshape.
It records which backend a given operator resolves to, behind an explicit
environment switch. The default path is the unchanged original vllm_fl
dispatch (Triton / FlagGems); BoltOPs is neither imported nor active unless
``Q4_MOE_BACKEND=boltops`` is set explicitly.

Safety contract
---------------
* Default (env unset / empty / ``default``): resolve to the original backend.
  The BoltOPs module is NOT imported at resolve time, and the resolved target
  string never references ``boltops``.
* Explicit ``Q4_MOE_BACKEND=boltops``: resolve to the BoltOPs implementation.
* Any other value fails closed (raises ``ValueError``) instead of silently
  falling back to the original path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Mapping, Optional

ENV_VAR = "Q4_MOE_BACKEND"
DEFAULT_BACKEND = "default"
BOLTOPS_BACKEND = "boltops"


@dataclass(frozen=True)
class BackendImpl:
    """One implementation of one op under one backend id."""

    backend: str
    # Human-readable dotted import/attr target, e.g. ``boltops.fused_experts``.
    target: str
    # Module to lazy-import on activation; ``None`` means the original path
    # (no third-party module is imported).
    module: Optional[str]
    description: str

    @property
    def is_boltops(self) -> bool:
        return self.backend == BOLTOPS_BACKEND


# Original (default) implementation. No BoltOPs module is imported.
_ORIGIN = BackendImpl(
    backend=DEFAULT_BACKEND,
    target="vllm_fl.dispatch:fused_experts (original Triton/FlagGems path)",
    module=None,
    description="Unchanged original vLLM / vllm_fl dispatch path.",
)


def _boltops(backend_target: str, description: str) -> BackendImpl:
    return BackendImpl(
        backend=BOLTOPS_BACKEND,
        target=backend_target,
        module="boltops",
        description=description,
    )


# op_name -> {backend_id: BackendImpl}.
#
# MoE entry point mirrors the vLLM ``fused_experts`` signature. The four GDN
# ops are the Qwen4 gated-delta-rule recurrent kernels; they share the same
# default-off policy.
_REGISTRY: Dict[str, Dict[str, BackendImpl]] = {
    "fused_moe": {
        DEFAULT_BACKEND: _ORIGIN,
        BOLTOPS_BACKEND: _boltops(
            "boltops.fused_experts",
            "BoltOPs fused MoE experts (gfx936 tuned).",
        ),
    },
    "fused_recurrent_gated_delta_rule_packed_decode": {
        DEFAULT_BACKEND: _ORIGIN,
        BOLTOPS_BACKEND: _boltops(
            "boltops.fla.gdn.fused_recurrent_gated_delta_rule_packed_decode",
            "BoltOPs GDN packed-decode recurrent state update.",
        ),
    },
    "chunk_fwd_o": {
        DEFAULT_BACKEND: _ORIGIN,
        BOLTOPS_BACKEND: _boltops(
            "boltops.fla.gdn.chunk_fwd_o",
            "BoltOPs GDN chunk forward output kernel.",
        ),
    },
    "recompute_w_u_fwd": {
        DEFAULT_BACKEND: _ORIGIN,
        BOLTOPS_BACKEND: _boltops(
            "boltops.fla.gdn.recompute_w_u_fwd",
            "BoltOPs GDN forward W/U recompute.",
        ),
    },
    "gdn_qkvzba_split": {
        DEFAULT_BACKEND: _ORIGIN,
        BOLTOPS_BACKEND: _boltops(
            "boltops.fla.gdn.gdn_qkvzba_split",
            "BoltOPs GDN Q/K/V/Z/B/A split helper.",
        ),
    },
}


def list_ops() -> list[str]:
    """Return the registered operator names."""
    return list(_REGISTRY)


def _normalize(raw: Optional[str]) -> str:
    if raw is None:
        return DEFAULT_BACKEND
    value = raw.strip().lower()
    return value if value else DEFAULT_BACKEND


def _env_get(env: Optional[Mapping[str, str]], key: str) -> Optional[str]:
    if env is None:
        return os.environ.get(key)
    return env.get(key)


def selected_backend(op_name: str, env: Optional[Mapping[str, str]] = None) -> str:
    """Return the selected backend id for ``op_name`` from the env switch."""
    return _normalize(_env_get(env, ENV_VAR))


def resolve(op_name: str, env: Optional[Mapping[str, str]] = None) -> BackendImpl:
    """Resolve ``op_name`` to its ``BackendImpl`` for the current env.

    Raises:
        KeyError: if ``op_name`` is not registered.
        ValueError: if the selected backend is unknown (fail closed).
    """
    if op_name not in _REGISTRY:
        raise KeyError(f"op {op_name!r} is not registered")
    table = _REGISTRY[op_name]
    backend = selected_backend(op_name, env)
    if backend not in table:
        raise ValueError(
            f"Unknown {ENV_VAR}={backend!r} for op {op_name!r}; "
            f"expected one of {sorted(table)}"
        )
    return table[backend]


def is_boltops_active(env: Optional[Mapping[str, str]] = None) -> bool:
    """True only when the env switch explicitly selects BoltOPs."""
    return _normalize(_env_get(env, ENV_VAR)) == BOLTOPS_BACKEND
