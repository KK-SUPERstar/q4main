"""Ownership registry for processes started by this task.

Command-line matching is not proof of ownership: the acceptance runner, another
task's probe, and a stale worker all carry similar strings. A pid alone is not
proof either, because pids are reused.

This module makes ownership a fact recorded at start time. A record carries the
pid, its process group and session, the kernel's start time for that pid, and
the role it plays. A process is owned only when the recorded start time still
matches what the kernel reports now, which is what makes pid reuse detectable.

Cleanup never enumerates the machine looking for a pattern. It walks the
registry, re-validates each record, and signals only what survives.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field

PROC_ROOT = "/proc"


def _read_stat(pid: int, proc_root: str = PROC_ROOT):
    """(ppid, pgid, sid, starttime) for pid, or None if it is gone.

    comm may contain spaces and parentheses, so the fields are split from the
    right of the last ')'. Offsets are counted from the state field.
    """
    try:
        with open(f"{proc_root}/{pid}/stat", "rb") as f:
            raw = f.read().decode("utf-8", "replace")
    except OSError:
        return None
    try:
        rest = raw.rsplit(")", 1)[1].split()
        ppid, pgid, sid = int(rest[1]), int(rest[2]), int(rest[3])
        starttime = int(rest[19])
    except (IndexError, ValueError):
        return None
    return ppid, pgid, sid, starttime


def _cmdline(pid: int, proc_root: str = PROC_ROOT) -> str:
    try:
        with open(f"{proc_root}/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
    except OSError:
        return ""


def _uid(pid: int, proc_root: str = PROC_ROOT):
    try:
        with open(f"{proc_root}/{pid}/status") as f:
            for line in f:
                if line.startswith("Uid:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return None


@dataclass
class ProcRecord:
    pid: int
    pgid: int
    sid: int
    starttime: int
    role: str
    uid: int = -1
    ppid: int = -1
    cmd: str = ""
    registered_at: float = field(default_factory=time.time)

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class Ownership:
    record: ProcRecord
    alive: bool
    starttime_matches: bool
    pgid_matches: bool
    reason: str = ""

    @property
    def owned(self) -> bool:
        return self.alive and self.starttime_matches

    def as_dict(self):
        return {
            "pid": self.record.pid, "role": self.record.role,
            "alive": self.alive, "starttime_matches": self.starttime_matches,
            "pgid_matches": self.pgid_matches, "owned": self.owned,
            "reason": self.reason,
        }


class Registry:
    """The set of processes this task started, and the proof of it."""

    def __init__(self, path=None, proc_root: str = PROC_ROOT):
        self.path = path
        self.proc_root = proc_root
        self.records: dict[int, ProcRecord] = {}

    # -- registration -----------------------------------------------------
    def register(self, pid: int, role: str) -> ProcRecord | None:
        st = _read_stat(pid, self.proc_root)
        if st is None:
            return None
        ppid, pgid, sid, starttime = st
        rec = ProcRecord(pid=pid, pgid=pgid, sid=sid, starttime=starttime,
                         role=role, uid=_uid(pid, self.proc_root) or -1,
                         ppid=ppid, cmd=_cmdline(pid, self.proc_root)[:300])
        self.records[pid] = rec
        return rec

    def refresh_cmd(self, pid: int) -> bool:
        """Re-read argv for a record whose identity still matches.

        Registration may land in the fork/exec window, where /proc/<pid>/cmdline
        still reports the parent's argv. The label is cosmetic - ownership is
        (pid, starttime) - but a stale one misleads the report and, worse, used
        to make cleanup classify its own worker as protected. Refreshing it once
        the child has exec'ed fixes the label; it never decides ownership.
        """
        rec = self.records.get(pid)
        if rec is None:
            return False
        o = self.check(pid)
        if not (o and o.owned):
            return False
        rec.cmd = _cmdline(pid, self.proc_root)[:300]
        return True

    def register_tree(self, root_pid: int, role: str) -> list:
        """Register root_pid and every descendant found at this instant."""
        out, stack = [], [root_pid]
        seen = set()
        while stack:
            pid = stack.pop()
            if pid in seen:
                continue
            seen.add(pid)
            rec = self.register(pid, role)
            if rec:
                out.append(rec)
            for child in self._children(pid):
                stack.append(child)
        return out

    def _children(self, pid: int):
        kids = []
        try:
            entries = os.listdir(self.proc_root)
        except OSError:
            return kids
        for e in entries:
            if not e.isdigit():
                continue
            st = _read_stat(int(e), self.proc_root)
            if st and st[0] == pid:
                kids.append(int(e))
        return kids

    # -- validation -------------------------------------------------------
    def check(self, pid: int) -> Ownership | None:
        rec = self.records.get(pid)
        if rec is None:
            return None
        st = _read_stat(pid, self.proc_root)
        if st is None:
            return Ownership(rec, alive=False, starttime_matches=False,
                             pgid_matches=False, reason="gone")
        _, pgid, _, starttime = st
        match = starttime == rec.starttime
        return Ownership(
            rec, alive=True, starttime_matches=match,
            pgid_matches=(pgid == rec.pgid),
            reason="" if match else "pid reused (starttime differs)")

    def owned(self) -> list:
        out = []
        for pid in list(self.records):
            o = self.check(pid)
            if o and o.owned:
                out.append(o)
        return out

    def prune(self) -> list:
        """Drop records whose process is gone or whose pid was reused."""
        dropped = []
        for pid in list(self.records):
            o = self.check(pid)
            if not (o and o.owned):
                dropped.append({"pid": pid, "reason": o.reason if o else "gone"})
                del self.records[pid]
        return dropped

    # -- persistence ------------------------------------------------------
    def as_dict(self):
        return {"records": [r.as_dict() for r in self.records.values()]}

    def save(self, path=None):
        target = path or self.path
        if not target:
            return None
        dirname = os.path.dirname(os.path.abspath(target)) or "."
        os.makedirs(dirname, exist_ok=True)
        tmp = f"{target}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(self.as_dict(), f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
        return target

    @classmethod
    def load(cls, path, proc_root: str = PROC_ROOT):
        reg = cls(path=path, proc_root=proc_root)
        try:
            with open(path) as f:
                data = json.load(f)
        except (OSError, ValueError):
            return reg
        for d in data.get("records", []):
            rec = ProcRecord.from_dict(d)
            reg.records[rec.pid] = rec
        return reg
