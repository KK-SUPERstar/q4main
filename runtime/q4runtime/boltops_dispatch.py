"""BoltOPs backend selection for the q4 MoE / GDN dispatch (DEFAULT OFF).

Production chain (read-only reference, this repo does not reshape it):

  upstream vllm_fl fused_moe entry
    -> vllm_fl.dispatch.CachedOp -> vllm_fl.dispatch registry / policy

This module lives in q4main because the vLLM plugin is not ours to reshape.
It records which backend a given operator resolves to, behind BOTH an explicit
environment switch and the unified ``opt_registry`` gate. The default path is
the unchanged original vllm_fl dispatch (Triton / FlagGems); BoltOPs is
neither imported nor active unless the registry resolves the feature ON and
``Q4_MOE_BACKEND=boltops`` is set explicitly.

Safety contract
---------------
* Default (env unset / empty / ``default``): resolve to the original backend.
  The BoltOPs module is NOT imported at resolve time, and the resolved target
  string never references ``boltops``.
* Explicit ``Q4_MOE_BACKEND=boltops`` AND the registry feature enabled: resolve
  to the BoltOPs implementation.
* Registry OFF even when env asks for boltops: downgrade to the original
  backend and record a gate warning (never silently on).
* Any other env value fails closed (raises ``ValueError``) instead of silently
  falling back to the original path.

Registry mapping
----------------
The registry fids that gate this backend live in
``ops/common/opt_registry.py`` (``b01.boltops_moe``, ``b01.boltops_gdn``).
When :mod:`ops.common.opt_boot` has not run yet (e.g. standalone selector
unit tests), the gate reports ``None`` and the legacy env-only semantics are
preserved; once the Boot singleton has resolved the registry, its decision
overrides the env switch.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional

ENV_VAR = "Q4_MOE_BACKEND"
DEFAULT_BACKEND = "default"
BOLTOPS_BACKEND = "boltops"

log = logging.getLogger("q4.boltops")

# op_name -> registry fid that gates the third-party BoltOPs backend.
OP_FID: Dict[str, str] = {
    "fused_moe": "b01.boltops_moe",
    "fused_recurrent_gated_delta_rule_packed_decode": "b01.boltops_gdn",
    "chunk_fwd_o": "b01.boltops_gdn",
    "recompute_w_u_fwd": "b01.boltops_gdn",
    "gdn_qkvzba_split": "b01.boltops_gdn",
}

# Gate warnings collected when an explicit BoltOPs pick is downgraded by the
# registry. Read by acceptance / status reporting.
gate_warnings: List[str] = []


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


def _registry_state(fid: str,
                    registry_res: Optional[Mapping[str, object]]) -> Optional[bool]:
    """Registry enabled decision for ``fid``.

    * ``True``  - registry resolved the feature ON.
    * ``False`` - registry resolved the feature OFF.
    * ``None``  - registry not consulted (Boot not run / resolution absent);
                  callers fall back to the env-only legacy semantics.
    """
    if registry_res is not None:
        res = registry_res.get(fid)
    else:
        try:
            from ops.common import opt_boot
            res = opt_boot.BOOT.res.get(fid)
        except Exception:
            res = None
    if res is None:
        return None
    enabled = getattr(res, "enabled", None)
    return bool(enabled) if enabled is not None else None


def resolve(op_name: str,
            env: Optional[Mapping[str, str]] = None,
            registry_res: Optional[Mapping[str, object]] = None) -> BackendImpl:
    """Resolve ``op_name`` to its ``BackendImpl`` for the current env + registry.

    The registry gate overrides the env switch: a registry that resolved the
    feature OFF downgrades an explicit BoltOPs pick to the original backend and
    records a warning. The fail-closed semantics for unknown env values are
    unchanged.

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
    if backend == BOLTOPS_BACKEND:
        fid = OP_FID.get(op_name)
        gate = _registry_state(fid, registry_res)
        if gate is False:
            msg = (f"{ENV_VAR}=boltops for {op_name!r} refused: registry feature "
                   f"{fid} is OFF; downgrading to the original vllm_fl path")
            gate_warnings.append(msg)
            log.warning("[boltops] %s", msg)
            return _ORIGIN
    return table[backend]


def is_boltops_active(env: Optional[Mapping[str, str]] = None) -> bool:
    """True only when the env switch explicitly selects BoltOPs.

    This reflects the env switch alone; the final backend decision also applies
    the registry gate via :func:`resolve`.
    """
    return _normalize(_env_get(env, ENV_VAR)) == BOLTOPS_BACKEND
