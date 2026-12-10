"""What makes a pid the same process it was a moment ago.

A pid is a slot, not a name. As soon as a process is reaped the kernel may hand
the same number to a stranger, so any record that stores only a pid keeps
pointing somewhere after the fact - at a worker, at a shell, at nothing.

The kernel assigns the process start time once, at fork, and never reuses it for
that pid. `(pid, starttime)` is therefore the smallest honest identity available
without pidfd, and it is what this module exposes.

Command lines are deliberately *not* part of identity. argv is empty for
zombies and kernel threads, unreadable under hidepid or for another user's
process, and identical between a test runner and the worker it forked between
fork and execve. Each of those is a way for a cmdline test to answer wrongly:
"empty, so it is gone" skips a live process that still has to be cleaned up, and
"same string as mine, so it is mine" claims a stranger. argv is a label to show
a human, never proof.

The residual race is unavoidable without pidfd: `kill` takes a pid, not an
identity, so a read followed by a signal can still lose the slot in between.
pidfd (Linux 5.3+) closes it and is used when available; otherwise the identity
is re-read immediately before every signal, which narrows the window to the
syscall boundary and is reported as `via="pid"` so the caller knows.
"""
from __future__ import annotations

import os
import signal
from dataclasses import dataclass

PROC_ROOT = "/proc"

# States that mean "this pid exists but is no longer a running process".
# Z is a zombie awaiting its parent's wait(); X is a task being torn down.
DEAD_STATES = ("Z", "X")

# Verdicts. `unknown` is separate from `gone` on purpose: an unreadable /proc
# entry is not evidence that the process left, and treating it as gone is how a
# cleanup reports success while a worker keeps running.
SAME = "same"
ZOMBIE = "zombie"
REUSED = "reused"
GONE = "gone"
UNKNOWN = "unknown"


@dataclass(frozen=True)
class Identity:
    pid: int
    starttime: int
    ppid: int
    pgid: int
    sid: int
    state: str

    @property
    def dead(self) -> bool:
        return self.state in DEAD_STATES

    def as_dict(self):
        return {"pid": self.pid, "starttime": self.starttime, "ppid": self.ppid,
                "pgid": self.pgid, "sid": self.sid, "state": self.state}


def read(pid: int, proc_root: str = PROC_ROOT):
    """Identity of pid, or None when /proc has no entry for it.

    Raises OSError only for a reason other than "does not exist", so callers can
    tell an unreadable pid from an absent one.
    """
    try:
        with open(f"{proc_root}/{int(pid)}/stat", "rb") as f:
            raw = f.read().decode("utf-8", "replace")
    except FileNotFoundError:
        return None
    # comm may contain spaces and parentheses, so the fields are taken from the
    # right of the last ')'. Offsets start at the state field.
    try:
        rest = raw.rsplit(")", 1)[1].split()
        state = rest[0]
        ppid, pgid, sid = int(rest[1]), int(rest[2]), int(rest[3])
        starttime = int(rest[19])
    except (IndexError, ValueError):
        return None
    return Identity(pid=int(pid), starttime=starttime, ppid=ppid, pgid=pgid,
                    sid=sid, state=state)


def verdict(pid: int, starttime: int, proc_root: str = PROC_ROOT) -> str:
    """Is the process at `pid` still the one that had `starttime`?"""
    try:
        ident = read(pid, proc_root)
    except OSError:
        return UNKNOWN
    if ident is None:
        return GONE
    if ident.starttime != starttime:
        return REUSED
    if ident.dead:
        return ZOMBIE
    return SAME


def same(pid: int, starttime: int, proc_root: str = PROC_ROOT) -> bool:
    return verdict(pid, starttime, proc_root) == SAME


def state(pid: int, proc_root: str = PROC_ROOT):
    try:
        ident = read(pid, proc_root)
    except OSError:
        return None
    return ident.state if ident else None


def _send(pid, sig):
    """One signal, preferring pidfd so the target cannot be swapped underneath."""
    try:
        fd = os.pidfd_open(pid)
    except AttributeError:
        fd = None
    except OSError:
        fd = None
    if fd is not None:
        try:
            signal.pidfd_send_signal(fd, sig)
            return "pidfd"
        finally:
            os.close(fd)
    os.kill(pid, sig)
    return "pid"


def signal_same(pid: int, starttime: int, sig, proc_root: str = PROC_ROOT):
    """Signal pid only if it is still the recorded process.

    Returns (sent, how, error). `sent` is False for a reused, gone, zombie or
    unreadable pid, and in every one of those cases nothing was signalled.
    """
    v = verdict(pid, starttime, proc_root)
    if v != SAME:
        return False, None, v
    try:
        how = _send(pid, sig)
    except OSError as e:
        return False, None, f"{type(e).__name__}: {e}"
    return True, how, None


def group_signal_same(pid: int, starttime: int, pgid: int, sig,
                      proc_root: str = PROC_ROOT):
    """Signal a process group only when its leader is still the recorded one.

    A process group id is a pid, so it is reused exactly like one. Signalling a
    recycled pgid would hit an unrelated group, so three things must hold: the
    leader's identity is unchanged, it is still the leader, and the pid is the
    pgid.
    """
    v = verdict(pid, starttime, proc_root)
    if v != SAME:
        return False, None, v
    try:
        current = os.getpgid(pid)
    except OSError as e:
        return False, None, f"{type(e).__name__}: {e}"
    if current != pgid or pgid != pid:
        return False, None, "not the group leader"
    try:
        os.killpg(pgid, sig)
    except OSError as e:
        return False, None, f"{type(e).__name__}: {e}"
    return True, "pgid", None


def reap(pid: int, proc_root: str = PROC_ROOT) -> bool:
    """Collect a zombie only when it is this process's own child."""
    try:
        ident = read(pid, proc_root)
    except OSError:
        return False
    if ident is None or not ident.dead or ident.ppid != os.getpid():
        return False
    try:
        os.waitpid(pid, os.WNOHANG)
        return True
    except OSError:
        return False
