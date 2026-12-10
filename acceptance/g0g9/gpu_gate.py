"""GPU admission control for the dual-card gfx936 node.

Startup is refused unless every precondition holds. The rule is deliberately
strict: the utilization from the verified launch script is the requirement, not
a knob to turn down until a dirty card fits. A shortfall is a finding to report,
not something to absorb.

Everything that touches the OS goes through an injectable probe so the whole
module can be exercised on a CPU-only login node.
"""
from __future__ import annotations

import json
import os
import socket
import time
from dataclasses import dataclass, field

try:  # imported as part of the package
    from . import proc_identity
except ImportError:  # imported as a bare module
    from acceptance.g0g9 import proc_identity

ARCH_PREFIX = "gfx936"
CARDS_REQUIRED = 2
DEFAULT_PORT = 8001
# VRAM sampled at intervals; the state is only trusted when it stops moving.
SAMPLES = 3
SAMPLE_INTERVAL = 1.0
# Free VRAM may drift by this much between samples and still count as stable.
STABLE_TOLERANCE_GIB = 0.25


@dataclass
class GpuProc:
    pid: int
    user: str
    vram_mib: int
    cmd: str
    belongs_to_task: bool = False
    starttime: int = 0
    marker_match: bool = False

    def as_dict(self):
        return {
            "pid": self.pid, "user": self.user,
            "vram_mib": self.vram_mib, "cmd": self.cmd,
            "belongs_to_task": self.belongs_to_task,
            "starttime": self.starttime,
            "marker_match": self.marker_match,
        }


@dataclass
class CardState:
    index: int
    name: str
    arch: str
    cu: int
    total_gib: float
    free_gib: float
    used_gib: float
    procs: list = field(default_factory=list)

    def as_dict(self):
        return {
            "index": self.index, "name": self.name, "arch": self.arch,
            "cu": self.cu, "total_gib": round(self.total_gib, 2),
            "free_gib": round(self.free_gib, 2),
            "used_gib": round(self.used_gib, 2),
            "procs": [p.as_dict() for p in self.procs],
        }


@dataclass
class Admission:
    ok: bool
    cards: list = field(default_factory=list)
    required_free_gib: float = 0.0
    shortages: list = field(default_factory=list)
    residues: list = field(default_factory=list)
    suspects: list = field(default_factory=list)
    procs: list = field(default_factory=list)
    port_free: bool = True
    stable: bool = False
    samples: int = 0
    failures: list = field(default_factory=list)

    def as_dict(self):
        return {
            "ok": self.ok,
            "cards": [c.as_dict() for c in self.cards],
            "required_free_gib": self.required_free_gib,
            "shortages": self.shortages,
            "residues": [r.as_dict() for r in self.residues],
            "suspects": [r.as_dict() for r in self.suspects],
            "procs": [p.as_dict() for p in self.procs],
            "port_free": self.port_free,
            "stable": self.stable,
            "samples": self.samples,
            "failures": self.failures,
        }


def _read_proc_cmd(pid, proc_root="/proc"):
    try:
        with open(f"{proc_root}/{pid}/cmdline", "rb") as f:
            raw = f.read().replace(b"\0", b" ").strip()
        return raw.decode("utf-8", "replace")[:400]
    except OSError:
        return ""


def _read_proc_user(pid, proc_root="/proc"):
    try:
        with open(f"{proc_root}/{pid}/status") as f:
            for line in f:
                if line.startswith("Uid:"):
                    return line.split()[1]
    except OSError:
        pass
    return "?"


def _holds_gpu(pid):
    fd_dir = f"/proc/{pid}/fd"
    try:
        names = os.listdir(fd_dir)
    except OSError:
        return False
    for fd in names:
        try:
            target = os.readlink(f"{fd_dir}/{fd}")
        except OSError:
            continue
        if target == "/dev/kfd" or "/dev/dri/renderD" in target or "/dev/dri/card" in target:
            return True
    return False


def scan_gpu_procs(proc_root="/proc", markers=("acceptance/g0g9", "run_acceptance.sh",
                                               "model_probe.py", "vllm.entrypoints"),
                   registry=None):
    """Processes holding a GPU device node.

    `belongs_to_task` is a claim of ownership, so it comes from the registry -
    pid plus the kernel's start time - and from nothing else. `marker_match`
    keeps the argv hint because a human reading the table wants to know what the
    thing was running, but a string in argv proves nothing: it is absent for
    zombies, unreadable for another user's process, and copied verbatim by a
    child that has not exec'ed yet.

    Without a registry nothing is claimed as owned; callers get `marker_match`
    and can decide how conservative to be with an unprovable suspicion.
    """
    out = []
    for entry in os.listdir(proc_root):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == os.getpid():
            continue
        if not _holds_gpu(pid):
            continue
        cmd = _read_proc_cmd(pid, proc_root)
        try:
            ident = proc_identity.read(pid, proc_root)
        except OSError:
            ident = None
        own = registry.check(pid) if registry is not None else None
        out.append(GpuProc(pid=pid, user=_read_proc_user(pid, proc_root), vram_mib=0,
                           cmd=cmd, belongs_to_task=bool(own and own.owned),
                           starttime=ident.starttime if ident else 0,
                           marker_match=any(m in cmd for m in markers)))
    return out


def vram_from_smi(smi="/opt/hyhal/bin/hy-smi"):
    """Per-card total/used MiB from hy-smi. Returns [] when unavailable."""
    try:
        import subprocess
        r = subprocess.run([smi, "--showmeminfo", "vram"],
                           capture_output=True, text=True, timeout=20)
    except Exception:
        return []
    cards = []
    for line in r.stdout.splitlines():
        if "Total Memory" not in line:
            continue
        try:
            idx = int(line.split("[")[1].split("]")[0])
            mib = int(line.split(":")[-1].strip().split()[0])
        except (IndexError, ValueError):
            continue
        cards.append((idx, mib))
    if len(cards) % 2:
        return []
    totals, useds = {}, {}
    for idx, mib in cards:
        if idx not in totals:
            totals[idx] = mib
        else:
            useds[idx] = mib
    return [(i, totals[i] / 1024.0, useds.get(i, 0) / 1024.0) for i in sorted(totals)]


def read_cards(device_probe=None, smi_probe=vram_from_smi):
    """Cards as reported by torch (authoritative for arch) plus hy-smi (VRAM)."""
    cards = []
    smi = {i: (t, u) for i, t, u in (smi_probe() or [])}
    if device_probe is None:
        import torch
        device_probe = lambda: [
            {"index": i,
             "name": torch.cuda.get_device_properties(i).name,
             "arch": torch.cuda.get_device_properties(i).gcnArchName,
             "cu": torch.cuda.get_device_properties(i).multi_processor_count,
             "total_gib": torch.cuda.get_device_properties(i).total_memory / 2**30,
             "free_gib": torch.cuda.mem_get_info(i)[0] / 2**30}
            for i in range(torch.cuda.device_count())
        ]
    for d in device_probe():
        total = smi.get(d["index"], (d["total_gib"], 0))[0] or d["total_gib"]
        free = d["free_gib"]
        cards.append(CardState(
            index=d["index"], name=d["name"], arch=d["arch"], cu=d["cu"],
            total_gib=total, free_gib=free, used_gib=max(0.0, total - free)))
    return cards


def port_is_free(port, host="127.0.0.1"):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def sample_cards(n=SAMPLES, interval=SAMPLE_INTERVAL, reader=read_cards, sleep=time.sleep):
    """Take n readings and report whether free VRAM settled."""
    readings = []
    for i in range(n):
        readings.append(reader())
        if i < n - 1:
            sleep(interval)
    if not readings:
        return [], False, 0
    last = readings[-1]
    widths = []
    for i in range(len(last)):
        vals = [r[i].free_gib for r in readings if len(r) > i]
        if len(vals) != len(readings):
            return last, False, n
        widths.append(max(vals) - min(vals))
    # Stability is judged across every sample, not just the endpoints: a card
    # that is still draining can dip and recover and look settled at the ends.
    stable = len({len(r) for r in readings}) == 1 and all(
        w <= STABLE_TOLERANCE_GIB for w in widths)
    return last, stable, n


def check(util_required_gib=None, port=DEFAULT_PORT, reader=read_cards,
          proc_scanner=scan_gpu_procs, port_checker=port_is_free,
          n=SAMPLES, interval=SAMPLE_INTERVAL, sleep=time.sleep, registry=None):
    """Full admission check. Never lowers the requirement to pass.

    A GPU-holding process is a `residue` only when the registry proves it is
    ours. When argv matches a task marker but ownership cannot be proven, it is
    a `suspect`: reported separately and still refused, because fail-closed is
    the only safe answer to "something may be mine and I cannot tell" - but the
    report never claims ownership it does not have.
    """
    from . import serve_config

    res = Admission(ok=False)
    cards, stable, count = sample_cards(n, interval, reader, sleep)
    res.cards, res.stable, res.samples = cards, stable, count

    if len(cards) != CARDS_REQUIRED:
        res.failures.append(
            f"expected {CARDS_REQUIRED} GPUs, found {len(cards)}")
    for c in cards:
        if not c.arch.startswith(ARCH_PREFIX):
            res.failures.append(
                f"card {c.index} arch is {c.arch}, need {ARCH_PREFIX}*")
    if cards and not stable:
        res.failures.append(
            f"free VRAM did not settle over {count} samples "
            f"(tolerance {STABLE_TOLERANCE_GIB} GiB)")

    for c in cards:
        need = (util_required_gib if util_required_gib is not None
                else serve_config.required_free_gib(c.total_gib))
        res.required_free_gib = need
        if c.free_gib < need:
            res.shortages.append({
                "device": c.index,
                "free_gib": round(c.free_gib, 2),
                "required_gib": round(need, 2),
                "shortfall_gib": round(need - c.free_gib, 2),
                "used_gib": round(c.used_gib, 2),
            })

    if proc_scanner is scan_gpu_procs:
        procs = proc_scanner(registry=registry)
    else:
        procs = proc_scanner()
    res.procs = procs
    res.residues = [p for p in procs if p.belongs_to_task]
    res.suspects = [p for p in procs if p.marker_match and not p.belongs_to_task]

    for s in res.shortages:
        res.failures.append(
            f"device {s['device']}: free {s['free_gib']} GiB < required "
            f"{s['required_gib']} GiB, short by {s['shortfall_gib']} GiB")
    if res.residues:
        res.failures.append(
            f"{len(res.residues)} residual task process(es) still hold the GPU: "
            + ", ".join(str(p.pid) for p in res.residues))
    if res.suspects:
        res.failures.append(
            f"{len(res.suspects)} GPU process(es) match the task marker but "
            f"ownership cannot be proven, refusing to start: "
            + ", ".join(str(p.pid) for p in res.suspects))

    res.port_free = port_checker(port)
    if not res.port_free:
        res.failures.append(f"port {port} is already in use")

    res.ok = not res.failures
    return res


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--out")
    a = ap.parse_args()
    r = check(port=a.port)
    text = json.dumps(r.as_dict(), indent=2, ensure_ascii=False)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
    print(text)
    return 0 if r.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
