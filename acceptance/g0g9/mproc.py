"""Run N isolated rank processes and collect their JSON results.

Each rank gets its own process group so a wedged collective can be torn down
without touching the acceptance runner itself.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def run_ranks(py: str, script: Path, world_size: int, timeout_s: float,
              tmpdir: Path, addr: str,
              extra: Optional[List[str]] = None) -> Tuple[List[Optional[dict]], Dict[int, dict]]:
    tmpdir = Path(tmpdir)
    tmpdir.mkdir(parents=True, exist_ok=True)
    extra = extra or []

    procs = []
    outs = []
    for r in range(world_size):
        out = tmpdir / f"rank{r}.json"
        if out.exists():
            out.unlink()
        outs.append(out)
        cmd = [py, str(script),
               "--rank", str(r),
               "--world-size", str(world_size),
               "--addr", addr,
               "--out", str(out)] + list(extra)
        procs.append(subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, start_new_session=True))

    deadline = time.time() + timeout_s
    killed = False
    while any(p.poll() is None for p in procs):
        if time.time() > deadline:
            killed = True
            for p in procs:
                if p.poll() is None:
                    try:
                        os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                    except OSError:
                        pass
            break
        time.sleep(0.2)

    logs: Dict[int, dict] = {}
    for r, p in enumerate(procs):
        try:
            tail = (p.communicate(timeout=15)[0] or "")[-4000:]
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except OSError:
                pass
            tail = "<killed while collecting output>"
        logs[r] = {"rc": p.returncode, "log": tail, "killed_by_timeout": killed}

    results: List[Optional[dict]] = []
    for out in outs:
        if out.is_file():
            try:
                results.append(json.loads(out.read_text()))
            except json.JSONDecodeError:
                results.append(None)
        else:
            results.append(None)
    return results, logs


def pick_addr(base: int = 29500) -> str:
    """A loopback port unlikely to collide with the model server."""
    return f"127.0.0.1:{base + (os.getpid() % 400)}"
