"""Process-tree ownership and precise teardown.

Hard rule: never `pkill -f <pattern>`. Doing that killed the calling shell.
Every child is spawned into its own session/PGID; we record that PGID and
teardown targets exactly it, after re-verifying we are not in that group.
"""
from __future__ import annotations

import os
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


def _stat_field(pid: int, field_no: int) -> Optional[str]:
    """Read one field of /proc/<pid>/stat, 1-based, comm-safe."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    rparen = raw.rfind(")")
    if rparen < 0:
        return None
    rest = raw[rparen + 2:].split()
    j = field_no - 3
    if 0 <= j < len(rest):
        return rest[j]
    return None


def _as_int(v: Optional[str]) -> Optional[int]:
    if v is None:
        return None
    try:
        return int(v)
    except ValueError:
        return None


def state_of(pid: int) -> Optional[str]:
    return _stat_field(pid, 3)


def ppid_of(pid: int) -> Optional[int]:
    return _as_int(_stat_field(pid, 4))


def pgid_of(pid: int) -> Optional[int]:
    return _as_int(_stat_field(pid, 5))


def alive(pid: int) -> bool:
    st = state_of(pid)
    return st is not None and st != "Z"


def group_members(pgid: int) -> List[int]:
    out: List[int] = []
    try:
        entries = os.listdir("/proc")
    except OSError:
        return out
    for e in entries:
        if not e.isdigit():
            continue
        p = int(e)
        if pgid_of(p) == pgid:
            out.append(p)
    return sorted(out)


class SelfKillRefused(RuntimeError):
    """Refusing a teardown that would hit our own process group."""


@dataclass
class Child:
    name: str
    popen: subprocess.Popen
    pid: int = field(init=False)
    pgid: int = field(init=False)

    def __post_init__(self) -> None:
        self.pid = self.popen.pid
        g = pgid_of(self.pid)
        self.pgid = g if g is not None else self.pid

    def alive(self) -> bool:
        return self.popen.poll() is None


@dataclass
class Supervisor:
    """Spawns children in their own session; tears down by PGID only."""

    children: Dict[str, Child] = field(default_factory=dict)

    def spawn(self, name: str, argv, *, env=None, cwd=None,
              log_path: Optional[str] = None) -> Child:
        logf = None
        out = subprocess.DEVNULL
        if log_path is not None:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            logf = open(log_path, "ab")
            out = logf
        try:
            p = subprocess.Popen(
                argv, env=env, cwd=cwd,
                stdout=out, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            if logf is not None:
                logf.close()
        c = Child(name=name, popen=p)
        self.children[name] = c
        return c

    def teardown(self, name: str, *, grace: float = 5.0) -> Dict[str, object]:
        c = self.children.get(name)
        if c is None:
            return {"name": name, "result": "unknown_child"}
        pgid = c.pgid
        try:
            own = os.getpgid(0)
        except OSError:
            own = -1
        if pgid == own:
            raise SelfKillRefused(
                f"{name}: pgid {pgid} is the caller's own group, refusing"
            )
        before = group_members(pgid)
        signals: List[str] = []
        if before:
            try:
                os.killpg(pgid, signal.SIGTERM)
                signals.append("SIGTERM")
            except ProcessLookupError:
                pass
            deadline = time.time() + grace
            while time.time() < deadline:
                if not group_members(pgid):
                    break
                time.sleep(0.05)
            if group_members(pgid):
                try:
                    os.killpg(pgid, signal.SIGKILL)
                    signals.append("SIGKILL")
                except ProcessLookupError:
                    pass
                time.sleep(0.05)
        try:
            c.popen.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass
        return {
            "name": name,
            "pgid": pgid,
            "members_before": before,
            "signals": signals or ["already_gone"],
            "members_after": group_members(pgid),
        }

    def teardown_all(self, *, grace: float = 5.0) -> List[Dict[str, object]]:
        return [self.teardown(n, grace=grace) for n in list(self.children)]

    def reap_all(self) -> None:
        for c in self.children.values():
            try:
                c.popen.wait(timeout=0.1)
            except subprocess.TimeoutExpired:
                pass


def find_orphans(pgid: int) -> List[int]:
    """Members of pgid that lost their parent into init or out of the group."""
    out: List[int] = []
    me = os.getpid()
    for pid in group_members(pgid):
        if pid == me:
            continue
        pp = ppid_of(pid)
        if pp is None or pp == 1 or pgid_of(pp) != pgid:
            out.append(pid)
    return out
