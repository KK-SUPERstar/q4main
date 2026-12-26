"""Q4 Mono Runtime v1 configuration and independent feature switches.

All new execution paths are default-off at the shipping boundary. The integrated
runtime candidate is enabled explicitly with Q4_MONO_RUNTIME=1; individual
candidates keep their own switches and can be rolled back independently.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from typing import Dict, List

_TRUE = {"1", "true", "TRUE", "yes", "on"}
_FALSE = {"0", "false", "FALSE", "no", "off", ""}


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    raise ValueError(f"invalid boolean env {name}={raw!r}")


def env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return default if raw is None or raw == "" else int(raw)


@dataclass
class MonoRuntimeConfig:
    # core runtime gate
    runtime_enabled: bool = False
    tp_comm: str = "hostar"          # rccl | hostar
    graph_enabled: bool = True
    m: int = 3
    layers: int = 40
    layer_indices: str = ""          # optional comma list (single-layer tests)
    weight_policy: str = "reuse_by_kind"  # reuse_by_kind | per_layer
    host_ar_nt: int = 1024
    # frozen/integrated feature switches
    dispatch_m3: bool = False
    head_argmax_fused: bool = False
    mtp_draft_whole: bool = False
    gdn_ab_strided: bool = False
    hc_inj_pack: bool = False
    ar_inplace: bool = False
    # new structural candidate
    qsa_hc_prep_fused: bool = False
    # acceptance / stress knobs
    exact_steps: int = 20
    stress_reps: int = 100
    time_reps: int = 30
    swift_switch_steps: int = 3
    quick: bool = False
    head_test: bool = True
    shm_name: str = ""

    @classmethod
    def from_env(cls) -> "MonoRuntimeConfig":
        runtime_enabled = env_bool("Q4_MONO_RUNTIME", False)
        default_comm = "hostar" if runtime_enabled else "rccl"
        cfg = cls(
            runtime_enabled=runtime_enabled,
            tp_comm=os.getenv("Q4_MONO_TP_COMM", default_comm).strip().lower(),
            graph_enabled=env_bool("Q4_MONO_GRAPH", True),
            m=env_int("Q4_MONO_M", env_int("Q4_MR_M", 3)),
            layers=env_int("Q4_MONO_LAYERS", env_int("Q4_MR_LAYERS", 40)),
            layer_indices=os.getenv("Q4_MONO_LAYER_INDICES", "").strip(),
            weight_policy=os.getenv("Q4_MONO_WEIGHT_POLICY", "reuse_by_kind").strip(),
            host_ar_nt=env_int("Q4_MONO_HOST_AR_NT", 1024),
            dispatch_m3=env_bool("Q4_DISPATCH_M3", False),
            head_argmax_fused=env_bool("Q4_HEAD_ARGMAX_FUSED", False),
            mtp_draft_whole=env_bool("Q4_MTP_DRAFT_WHOLE", False),
            gdn_ab_strided=env_bool("Q4_GDN_AB_STRIDED", False),
            hc_inj_pack=env_bool("Q4_HC_INJ_PACK", False),
            ar_inplace=env_bool("Q4_AR_INPLACE", False),
            qsa_hc_prep_fused=env_bool("Q4_FUSE_QSA_HC_PREP", False),
            exact_steps=env_int("Q4_MONO_EXACT_STEPS", env_int("Q4_MR_EXACT_STEPS", 20)),
            stress_reps=env_int("Q4_MONO_STRESS_REPS", env_int("Q4_MR_STRESS_REPS", 100)),
            time_reps=env_int("Q4_MONO_TIME_REPS", env_int("Q4_MR_TIME_REPS", 30)),
            swift_switch_steps=env_int("Q4_MONO_SWITCH_STEPS", 3),
            quick=env_bool("Q4_MONO_QUICK", env_bool("Q4_MR_QUICK", False)),
            head_test=env_bool("Q4_MONO_HEAD_TEST", env_bool("Q4_MR_HEAD_TEST", True)),
            shm_name=os.getenv("Q4_MONO_SHM", os.getenv("Q4_MR_SHM", "")).strip(),
        )
        if cfg.quick:
            cfg.exact_steps = min(cfg.exact_steps, 3)
            cfg.stress_reps = min(cfg.stress_reps, 10)
            cfg.time_reps = min(cfg.time_reps, 5)
        return cfg

    def to_dict(self) -> Dict:
        return asdict(self)


FEATURE_FLAGS = [
    {
        "env": "Q4_MONO_RUNTIME",
        "default": "0",
        "scope": "mono_target_runtime",
        "status": "integration_gate",
        "rollback": "Q4_MONO_RUNTIME=0",
        "notes": "0 keeps upstream vLLM/modular path; 1 selects Mono Runtime v1 candidate path.",
    },
    {
        "env": "Q4_MONO_TP_COMM",
        "default": "hostar(if runtime on) / rccl",
        "scope": "mono_target_runtime",
        "status": "live_candidate",
        "rollback": "Q4_MONO_TP_COMM=rccl",
        "notes": "Target layer TP2 all-reduce backend: hostar (1-CTA host-pinned kernel) or rccl baseline.",
    },
    {
        "env": "Q4_FUSE_QSA_HC_PREP",
        "default": "0",
        "scope": "mono_target_runtime",
        "status": "new_cross_module_candidate",
        "rollback": "Q4_FUSE_QSA_HC_PREP=0",
        "notes": "Fuse QSA HC segment + QSA prepare into one 240x512 persistent kernel launch.",
        "conflicts": [],
    },
    {
        "env": "Q4_DISPATCH_M3",
        "default": "0",
        "scope": "vllm_modular_overlay",
        "status": "frozen_candidate",
        "rollback": "Q4_DISPATCH_M3=0",
        "notes": "Shape-keyed split-K Linear -> GEMM fallback; not on Mono split-kernel path, staged as vLLM overlay.",
        "conflicts": ["Q4_GDN_GEMM_FAST (GDN shapes)", "Q4_HC_SILU_EPI (M=3 HC down)"],
    },
    {
        "env": "Q4_HEAD_ARGMAX_FUSED",
        "default": "0",
        "scope": "mono_runtime_head_stage / vllm_overlay",
        "status": "frozen_candidate_integrated",
        "rollback": "Q4_HEAD_ARGMAX_FUSED=0",
        "notes": "Fused lm_head + per-block argmax epilogue; runtime can append it to the same CUDA Graph.",
        "conflicts": ["Q4_MTP_DRAFT_WHOLE (draft head overlap)"],
    },
    {
        "env": "Q4_MTP_DRAFT_WHOLE",
        "default": "0",
        "scope": "vllm_mtp_overlay",
        "status": "frozen_candidate",
        "rollback": "Q4_MTP_DRAFT_WHOLE=0",
        "notes": "Dual-norm preamble + draft head/argmax/pair tail; M>=2 norm has 1-ULP differences.",
        "conflicts": ["Q4_HEAD_ARGMAX_FUSED (draft head overlap)"],
    },
    {
        "env": "Q4_GDN_AB_STRIDED",
        "default": "0",
        "scope": "vllm_modular_overlay",
        "status": "frozen_candidate",
        "rollback": "Q4_GDN_AB_STRIDED=0",
        "notes": "Remove b/a contiguous copies in GDN verify; requires Q4_GDN_STRIDED=1.",
        "conflicts": [],
    },
    {
        "env": "Q4_HC_INJ_PACK",
        "default": "0",
        "scope": "vllm_modular_overlay",
        "status": "frozen_candidate",
        "rollback": "Q4_HC_INJ_PACK=0",
        "notes": "Pack HC SiLU + stride-272 injection contiguous in one Triton kernel.",
        "conflicts": ["Q4_HC_SILU_EPI"],
    },
    {
        "env": "Q4_AR_INPLACE",
        "default": "0",
        "scope": "vllm_modular_overlay",
        "status": "frozen_candidate_pending_alias_validation",
        "rollback": "Q4_AR_INPLACE=0",
        "notes": "In-place RowParallel all-reduce; production buffer alias/Graph lifecycle/cross-request isolation still unverified.",
        "conflicts": [],
    },
]


def feature_flags_by_env() -> Dict[str, Dict]:
    return {f["env"]: f for f in FEATURE_FLAGS}


def validate_config(cfg: MonoRuntimeConfig) -> List[str]:
    errors: List[str] = []
    if cfg.tp_comm not in ("rccl", "hostar"):
        errors.append(f"unsupported Q4_MONO_TP_COMM={cfg.tp_comm!r}")
    if not (1 <= cfg.m <= 4):
        errors.append(f"M must be 1..4, got {cfg.m}")
    if not (1 <= cfg.layers <= 40):
        errors.append(f"layers must be 1..40, got {cfg.layers}")
    if cfg.weight_policy not in ("reuse_by_kind", "per_layer"):
        errors.append(f"unsupported weight policy {cfg.weight_policy!r}")
    if cfg.head_argmax_fused and cfg.mtp_draft_whole:
        errors.append("Q4_HEAD_ARGMAX_FUSED and Q4_MTP_DRAFT_WHOLE overlap on draft head; enable at most one")
    if cfg.qsa_hc_prep_fused and not cfg.runtime_enabled:
        errors.append("Q4_FUSE_QSA_HC_PREP requires Q4_MONO_RUNTIME=1")
    return errors


def validate_warnings(cfg: MonoRuntimeConfig) -> List[str]:
    warnings: List[str] = []
    if cfg.ar_inplace:
        warnings.append("Q4_AR_INPLACE remains pending production buffer alias / Graph lifecycle / cross-request isolation")
    if cfg.mtp_draft_whole:
        warnings.append("Q4_MTP_DRAFT_WHOLE is not bit-exact for M>=2 norm and overlaps head candidate")
    if cfg.runtime_enabled and cfg.tp_comm == "hostar":
        warnings.append("Host AR peer wait has no timeout watchdog; dual ranks must execute strictly isomorphic graphs")
    if not cfg.runtime_enabled and any(
        [cfg.dispatch_m3, cfg.head_argmax_fused, cfg.mtp_draft_whole,
         cfg.gdn_ab_strided, cfg.hc_inj_pack, cfg.ar_inplace]
    ):
        warnings.append("runtime gate is off; only modular overlay flags are set")
    return warnings