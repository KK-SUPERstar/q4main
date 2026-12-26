"""Native shared-library loader for Mono Runtime v1."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Dict

from .weights import NATIVE_DIR
import sys

if str(NATIVE_DIR) not in sys.path:
    sys.path.insert(0, str(NATIVE_DIR))
import mono_engine as me  # noqa: E402

DEFAULT_SPLIT_LIB = "/root/q4-release/app/libs/q4mono_l15/libq4layersplit_optl15_rebuild.so"


def default_build_dir() -> Path:
    return Path(os.getenv("Q4_MONO_BUILD_DIR", str(NATIVE_DIR / "build")))


def load_libs(build_dir: str | Path | None = None) -> Dict[str, ctypes.CDLL]:
    build = Path(build_dir) if build_dir else default_build_dir()
    split_path = os.getenv("Q4_MONO_SPLIT_LIB", DEFAULT_SPLIT_LIB)
    paths = {
        "split": split_path,
        "target": str(build / "libq4targetlayer.so"),
        "qsa_prep": str(build / "libq4qsa_prepare.so"),
        "qsa_idx": str(build / "libq4qsa_indexer.so"),
        "qsa_ct": str(build / "libq4qsa_core_tail.so"),
        "fused_qsa_hc_prep": str(build / "libq4fused_qsa_hc_prep.so"),
    }
    L: Dict[str, ctypes.CDLL] = {}
    for name, path in paths.items():
        if not Path(path).exists():
            raise FileNotFoundError(f"native library {name} missing: {path}")
        L[name] = ctypes.CDLL(path)

    S, T = L["split"], L["target"]
    for nm in ("q4_split_hc_launch", "q4_split_gdn_mixer_launch", "q4_split_moe_launch"):
        getattr(S, nm).argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        getattr(S, nm).restype = ctypes.c_int
    T.q4_target_host_ar_nt_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
    ]
    T.q4_target_host_ar_nt_launch.restype = ctypes.c_int
    for lib_key, fn in (
        ("qsa_prep", "q4_qsa_prepare_launch"),
        ("qsa_idx", "q4_qsa_indexer_launch"),
        ("qsa_ct", "q4_qsa_core_tail_launch"),
        ("fused_qsa_hc_prep", "q4_qsa_hc_prep_launch"),
    ):
        f = getattr(L[lib_key], fn)
        if lib_key == "fused_qsa_hc_prep":
            f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        else:
            f.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        f.restype = ctypes.c_int
    me._LIBS = L
    L["_paths"] = paths  # type: ignore[assignment]
    return L