"""Device and runtime probing.

Every answer here comes from asking the machine, never from a folder name.
All probes degrade to None/[] instead of raising when no device exists, so the
suite still runs on a CPU node without pretending.
"""
from __future__ import annotations

import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

_ARCH = re.compile(r"\bgfx[0-9a-f]{3,4}\b")

RCCL_CANDIDATES = ("lib/librccl.so.1.0", "lib/librccl.so.1",
                   "lib/librccl.so", "lib64/librccl.so.1")


def _cap(argv, timeout: float = 20.0) -> Optional[str]:
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if p.returncode != 0:
        return None
    return p.stdout


def _arch_of(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    hits = _ARCH.findall(text)
    if not hits:
        return None
    uniq = sorted(set(hits))
    return uniq[0] if len(uniq) == 1 else "/".join(uniq)


def arch_from_rocminfo() -> Optional[str]:
    return _arch_of(_cap(["rocminfo"], 30))


def arch_from_hysmi() -> Optional[str]:
    return _arch_of(_cap(["hy-smi", "--showproductname"], 20))


def arch_from_hipconfig() -> Optional[str]:
    return _arch_of(_cap(["hipconfig", "--version"], 20))


def arch_from_torch() -> Optional[str]:
    try:
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
            return None
        prop = torch.cuda.get_device_properties(0)
        return _arch_of(str(getattr(prop, "gcnArchName", "")))
    except Exception:
        return None


def arch_from_operator(ops_dir) -> Optional[str]:
    """What the compiled kernel itself reports - the least fakeable source."""
    import ctypes
    p = Path(ops_dir) / "libq4gemv.so"
    if not p.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(p), mode=ctypes.RTLD_GLOBAL)
        lib.q4_probe.restype = ctypes.c_char_p
        raw = lib.q4_probe()
        if not raw:
            return None
        return _arch_of(raw.decode(errors="replace"))
    except Exception:
        return None


def arch_sources(ops_dir=None) -> Dict[str, Optional[str]]:
    return {
        "rocminfo": arch_from_rocminfo(),
        "hy-smi": arch_from_hysmi(),
        "hipconfig": arch_from_hipconfig(),
        "torch": arch_from_torch(),
        "operator": arch_from_operator(ops_dir) if ops_dir else None,
    }


def consensus_arch(sources: Dict[str, Optional[str]],
                   min_sources: int = 2) -> Optional[str]:
    """Agreement required. Mixed architectures produce None, never a guess."""
    values = [v for v in sources.values() if v and "/" not in v]
    if len(values) < min_sources:
        return None
    counts = Counter(values)
    top, n = counts.most_common(1)[0]
    if n != len(values):
        return None  # disagreement: refuse rather than pick a winner
    return top


def torch_devices() -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    try:
        import torch
        if not torch.cuda.is_available():
            return out
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            out.append({
                "index": i,
                "name": p.name,
                "arch": str(getattr(p, "gcnArchName", "")),
                "cu": int(getattr(p, "multi_processor_count", 0)),
                "vram_gib": round(p.total_memory / 2**30, 2),
            })
    except Exception:
        pass
    return out


def rccl_info(dtk) -> Dict[str, object]:
    """RCCL has no canonical version string; record what is verifiable.

    librccl in this DTK carries the literal warning
    'Missing "HSA_FORCE_FINE_GRAIN_PCIE=1" from environment ... hang!'
    so we record whether that string is present - it explains why the launch
    script sets the variable, and it is checkable.
    """
    dtk = Path(dtk)
    for rel in RCCL_CANDIDATES:
        cand = dtk / rel
        if not cand.exists():
            continue
        info: Dict[str, object] = {"found": True, "path": str(cand)}
        try:
            info["size_bytes"] = cand.stat().st_size
        except OSError:
            pass
        try:
            p = subprocess.run(
                ["sh", "-c",
                 f"strings -a '{cand}' | grep -c HSA_FORCE_FINE_GRAIN_PCIE"],
                capture_output=True, text=True, timeout=90)
            info["fine_grain_warning_present"] = p.stdout.strip() not in ("", "0")
        except (OSError, subprocess.TimeoutExpired):
            pass
        return info
    return {"found": False}


def rccl_version(dtk) -> Optional[str]:
    """Back-compat shim: the library path, since there is no version string."""
    info = rccl_info(dtk)
    return str(info.get("path")) if info.get("found") else None


def _from_hipconfig(key: str) -> Optional[str]:
    text = _cap(["hipconfig", "--version"], 20)
    if not text:
        return None
    for line in text.splitlines():
        if key.lower() in line.lower():
            return line.strip()
    return None


def hip_version() -> Optional[str]:
    return _from_hipconfig("HIP")


def hsa_version() -> Optional[str]:
    return _from_hipconfig("HSA")
