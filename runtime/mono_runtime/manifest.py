"""Release manifest, dependency inventory, and frozen-candidate inventory."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Dict, Iterable, List, Optional

from .config import FEATURE_FLAGS

RUNTIME_VERSION = "q4-mono-runtime-v1"
SCHEMA = "q4.mono_runtime.manifest.v1"
PACKAGE_ROOT = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(repo: Path, *args: str) -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), *args],
            check=True, capture_output=True, text=True,
        )
        return out.stdout.strip()
    except Exception:
        return None


def source_inventory(root: Path = PACKAGE_ROOT) -> List[Dict]:
    files = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(root).as_posix()
        files.append({
            "path": rel,
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })
    return files


def native_lib_inventory(build_dir: Path) -> List[Dict]:
    build_dir = Path(build_dir)
    if not build_dir.exists():
        return []
    out = []
    for p in sorted(build_dir.glob("*.so")):
        out.append({
            "path": str(p),
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })
    return out


def external_dependencies() -> Dict:
    dep = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "rocm_path": os.getenv("ROCM_PATH", ""),
        "split_lib_path": os.getenv(
            "Q4_MONO_SPLIT_LIB",
            "/root/q4-release/app/libs/q4mono_l15/libq4layersplit_optl15_rebuild.so",
        ),
        "model_dir": os.getenv(
            "Q4_MONO_MODEL_DIR",
            "/root/q4-release/q4home/qwen4_vllm/model_qwen4_exp",
        ),
    }
    split = Path(dep["split_lib_path"])
    dep["split_lib_sha256"] = sha256_file(split) if split.exists() else None
    try:
        import torch
        dep["torch"] = getattr(torch, "__version__", None)
        dep["hip"] = getattr(getattr(torch, "version", None), "hip", None)
    except Exception as exc:  # pragma: no cover - inventory tolerates missing torch
        dep["torch_error"] = repr(exc)
    try:
        import triton
        dep["triton"] = getattr(triton, "__version__", None)
    except Exception:
        dep["triton"] = None
    return dep


def build_manifest(
    repo_root: Optional[Path] = None,
    build_dir: Optional[Path] = None,
) -> Dict:
    repo_root = Path(repo_root) if repo_root else PACKAGE_ROOT.parents[1]
    manifest = {
        "schema": SCHEMA,
        "runtime_version": RUNTIME_VERSION,
        "package_root": str(PACKAGE_ROOT),
        "repo_root": str(repo_root),
        "git": {
            "branch": _git(repo_root, "rev-parse", "--abbrev-ref", "HEAD"),
            "head": _git(repo_root, "rev-parse", "HEAD"),
            "upstream": os.getenv("Q4_MONO_UPSTREAM_COMMIT", ""),
            "describe": _git(repo_root, "describe", "--always", "--dirty"),
        },
        "feature_flags": FEATURE_FLAGS,
        "source_files": source_inventory(PACKAGE_ROOT),
        "native_libs": native_lib_inventory(build_dir) if build_dir else [],
        "dependencies": external_dependencies(),
        "rollback": {
            "production_default": "Q4_MONO_RUNTIME=0; all frozen candidates default 0",
            "tp_comm_baseline": "Q4_MONO_TP_COMM=rccl",
            "source_rollback": "checkout upstream commit / branch recorded in git.upstream",
        },
    }
    return manifest


def write_manifest(path: Path, manifest: Dict) -> None:
    Path(path).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")