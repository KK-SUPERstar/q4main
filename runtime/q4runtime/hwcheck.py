"""Hardware identity gate.

What this prevents: a gfx928 card was treated as gfx936 and every test after
that was measuring nothing. Architecture must be read from the device, never
from an env var someone typed by hand.
"""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

_ARCH_RE = re.compile(r"\bgfx[0-9a-f]{3,4}\b")


@dataclass(frozen=True)
class DeviceInfo:
    arch: str
    count: int
    vram_bytes: int
    source: str


class HardwareUnavailable(RuntimeError):
    """No device visible. On a CPU-only node this is expected, not an error."""


def _run(argv: Sequence[str], timeout: float = 10.0) -> Optional[str]:
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if p.returncode != 0:
        return None
    return p.stdout


def _from_rocminfo() -> Optional[DeviceInfo]:
    out = _run(["rocminfo"])
    if not out:
        return None
    archs = [a for a in _ARCH_RE.findall(out)]
    if not archs:
        return None
    # rocminfo repeats each agent; the CPU agent is 'gfx000'-less so keep all
    # distinct GPU archs and require agreement - mixed arch means a real problem
    uniq = sorted(set(archs))
    names = re.findall(r"Marketing Name:\s*(.+)", out)
    gpu_count = sum(1 for n in names if "CPU" not in n.upper() and n.strip())
    return DeviceInfo(
        arch=uniq[0] if len(uniq) == 1 else "/".join(uniq),
        count=max(gpu_count, 1),
        vram_bytes=0,
        source="rocminfo",
    )


def _from_hy_smi() -> Optional[DeviceInfo]:
    out = _run(["hy-smi", "--showproductname"])
    if not out:
        return None
    archs = _ARCH_RE.findall(out)
    if not archs:
        return None
    uniq = sorted(set(archs))
    return DeviceInfo(
        arch=uniq[0] if len(uniq) == 1 else "/".join(uniq),
        count=len(archs),
        vram_bytes=0,
        source="hy-smi",
    )


def _from_sysfs() -> Optional[DeviceInfo]:
    """Read the pci device id table DTK installs; no driver call needed."""
    cards = Path("/sys/class/drm")
    if not cards.is_dir():
        return None
    seen = set()
    for entry in cards.glob("card[0-9]*"):
        dev = entry / "device"
        if not dev.exists():
            continue
        try:
            devid = (dev / "device").read_text().strip()
            vendor = (dev / "vendor").read_text().strip()
        except OSError:
            continue
        if vendor.lower() not in ("0x1d94", "0x1002"):
            continue
        seen.add(devid)
    if not seen:
        return None
    return DeviceInfo(arch="unknown", count=len(seen), vram_bytes=0,
                      source=f"sysfs({len(seen)} cards)")


def probe() -> Optional[DeviceInfo]:
    """Best effort device identity. None means nothing visible."""
    for fn in (_from_rocminfo, _from_hy_smi, _from_sysfs):
        try:
            info = fn()
        except Exception:
            info = None
        if info is not None:
            return info
    return None


def require(expected_arch: str, expected_count: int,
            info: Optional[DeviceInfo] = None) -> DeviceInfo:
    """Hard gate: raises unless the device matches what we intend to test."""
    if info is None:
        info = probe()
    if info is None:
        raise HardwareUnavailable(
            "no GPU visible - this node cannot run the model; "
            "use a CPU node only for static tests"
        )
    if info.arch != expected_arch:
        raise RuntimeError(
            f"arch mismatch: device reports {info.arch}, expected {expected_arch}. "
            "Refusing to test against the wrong silicon."
        )
    if info.count < expected_count:
        raise RuntimeError(
            f"device count {info.count} < required {expected_count} for TP"
        )
    return info


def doctor(line: str) -> str:
    return f"HW: {line}"
