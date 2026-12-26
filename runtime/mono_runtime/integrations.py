"""Frozen candidate integration inventory and loaders.

Candidates that patch the vLLM modular path (Dispatch, MTP, boundary zero-copy)
are carried as source/patch overlays with independent switches. Head Argmax is
also directly callable from the integrated Mono graph harness. Nothing here
silently enables a patch; the acceptance manifest records hashes and flags.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Dict, List

from .config import feature_flags_by_env
from .manifest import PACKAGE_ROOT, sha256_file

FROZEN = PACKAGE_ROOT / "integrations" / "frozen"

FROZEN_ASSETS = {
    "Q4_DISPATCH_M3": {
        "kind": "vllm_modular_patch",
        "files": [
            "dispatch/q4_dispatch_m3.py",
            "dispatch/low_latency_gemm.dispatch.patch",
        ],
        "runtime_live_path": "not on Mono split-kernel path; staged for vLLM modular candidate run",
    },
    "Q4_HEAD_ARGMAX_FUSED": {
        "kind": "runtime_head_stage_and_vllm_patch",
        "files": ["head/q4_head_argmax_fused.py"],
        "runtime_live_path": "optional Mono Runtime head stage (same CUDA Graph coexistence validated)",
    },
    "Q4_MTP_DRAFT_WHOLE": {
        "kind": "vllm_mtp_patch",
        "files": [
            "mtp/q4_mtp_whole.py",
            "mtp/q4_mtp_draft_whole.patch",
        ],
        "runtime_live_path": "staged for vLLM MTP candidate run; M>=2 norm not bit-exact",
    },
    "Q4_GDN_AB_STRIDED": {
        "kind": "vllm_modular_patch",
        "files": ["zerocopy/q4_gdn_ab_strided.diff"],
        "runtime_live_path": "staged vLLM GDN overlay",
    },
    "Q4_HC_INJ_PACK": {
        "kind": "vllm_modular_patch",
        "files": [
            "zerocopy/hc_inj_pack.py",
            "zerocopy/q4_hc_inj_pack.diff",
        ],
        "runtime_live_path": "staged vLLM HC overlay",
    },
    "Q4_AR_INPLACE": {
        "kind": "vllm_modular_patch",
        "files": ["zerocopy/q4_ar_inplace.diff"],
        "runtime_live_path": "frozen/off pending buffer alias, Graph lifecycle, cross-request isolation",
    },
}


def validate_frozen_integrations() -> Dict:
    flags = feature_flags_by_env()
    out = {"assets": {}, "all_files_exist": True, "python_syntax_ok": True, "errors": []}
    for flag, spec in FROZEN_ASSETS.items():
        entries = []
        for rel in spec["files"]:
            p = FROZEN / rel
            if not p.exists():
                out["all_files_exist"] = False
                out["errors"].append(f"missing {p}")
                continue
            entry = {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)}
            if p.suffix == ".py":
                try:
                    compile(p.read_text(), str(p), "exec")
                    entry["syntax"] = "ok"
                except SyntaxError as exc:
                    out["python_syntax_ok"] = False
                    out["errors"].append(f"syntax error {p}: {exc}")
                    entry["syntax"] = f"error: {exc}"
            elif p.suffix in (".patch", ".diff"):
                text = p.read_text()
                entry["lines"] = len(text.splitlines())
                entry["has_diff_header"] = "diff --git" in text or "--- " in text
                if not entry["has_diff_header"]:
                    out["errors"].append(f"no diff header in {p}")
            entries.append(entry)
        out["assets"][flag] = {
            "kind": spec["kind"],
            "runtime_live_path": spec["runtime_live_path"],
            "flag": flags.get(flag),
            "files": entries,
        }
    return out


def load_dispatch_module():
    p = FROZEN / "dispatch" / "q4_dispatch_m3.py"
    spec = importlib.util.spec_from_file_location("q4_dispatch_m3_frozen", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_head_module():
    p = FROZEN / "head" / "q4_head_argmax_fused.py"
    spec = importlib.util.spec_from_file_location("q4_head_argmax_fused_frozen", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod