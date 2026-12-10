"""Failure forensics.

The old post-mortem was a log tail and a guess. Everything a failure needs is
captured into one timestamped directory with a machine-readable manifest:
phase trail, process tree, log tails, memory state, environment summary.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional


def _tree_snapshot(pgid: int) -> List[Dict[str, object]]:
    from . import proc

    rows: List[Dict[str, object]] = []
    for pid in proc.group_members(pgid):
        rows.append({
            "pid": pid,
            "ppid": proc.ppid_of(pid),
            "pgid": proc.pgid_of(pid),
            "state": proc.state_of(pid),
            "cmdline": _cmdline(pid),
        })
    return rows


def _cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\x00", b" ").decode(errors="replace").strip()


def _tail(path: str, n: int = 200) -> List[str]:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            back = min(size, 256 * 1024)
            f.seek(size - back)
            data = f.read().decode(errors="replace")
        return data.splitlines()[-n:]
    except OSError:
        return []


def _meminfo() -> Dict[str, str]:
    out: Dict[str, str] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines()[:8]:
            k, _, v = line.partition(":")
            out[k.strip()] = v.strip()
    except OSError:
        pass
    return out


def collect(outdir: str, *, reason: str, phase_trail: str = "",
            pgids: Iterable[int] = (), log_paths: Iterable[str] = (),
            clocks: Optional[Dict[str, object]] = None,
            extra: Optional[Dict[str, object]] = None) -> str:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    d = Path(outdir) / f"fail-{stamp}"
    d.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, object] = {
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "reason": reason,
        "phase_trail": phase_trail,
        "host": platform.node(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "meminfo": _meminfo(),
        "clocks": clocks or {},
        "extra": extra or {},
        "logs": {},
        "trees": {},
    }

    for pg in pgids:
        rows = _tree_snapshot(pg)
        manifest["trees"][str(pg)] = rows
        (d / f"tree-{pg}.json").write_text(json.dumps(rows, indent=2))

    for lp in log_paths:
        lines = _tail(lp)
        name = Path(lp).name or "log"
        manifest["logs"][name] = {"path": lp, "tail_lines": len(lines)}
        (d / f"tail-{name}.txt").write_text("\n".join(lines))

    try:
        out = subprocess.run(["dmesg", "--ctime"], capture_output=True,
                             text=True, timeout=5)
        if out.returncode == 0:
            (d / "dmesg-tail.txt").write_text("\n".join(out.stdout.splitlines()[-80:]))
    except (OSError, subprocess.TimeoutExpired):
        pass

    (d / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return str(d)
