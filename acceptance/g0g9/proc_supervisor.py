"""Supervise spawned children and keep their evidence intact.

Two problems this solves, both observed on the real node:

1. A spawned worker's stderr never reached the parent's log, so the only trace
   of a failure was "WorkerProc initialization failed". Here each child gets
   its own stdout and stderr file, written line by line and flushed immediately,
   so the file is complete even if the child is killed mid-write.

2. Cleanup used to send SIGTERM to a process that had already died, and the
   report then showed signal 15 as the cause of death. That overwrote the real
   fault. Here the observed exit is recorded first, and a signal we send is
   labelled as ours — the two are never conflated.

Children start in their own session, so the process group equals the child pid.
That makes the whole subtree addressable with killpg without touching the
supervisor or anything else on the machine.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field

TIMEOUT_GRACE_S = 5.0
POLL_INTERVAL_S = 0.05
TAIL_BYTES = 8000


@dataclass
class ExitInfo:
    role: str
    pid: int
    pgid: int | None
    returncode: int | None
    signal_no: int | None
    exit_kind: str
    terminated_by: str
    timed_out: bool
    duration_s: float
    stdout_path: str | None = None
    stderr_path: str | None = None
    has_traceback: bool = False
    exited_via_handler: bool = False
    stderr_tail: str = ""
    snapshot_path: str | None = None
    notes: dict = field(default_factory=dict)

    def as_dict(self):
        return asdict(self)

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    @property
    def own_fault(self) -> bool:
        """True when the child died of its own accord, not our cleanup."""
        return self.terminated_by == "child"


def _read_cmdline(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
    except OSError:
        return ""


def _pump(pipe, path, sink_holder):
    """Copy a pipe to a file line by line, flushing as we go."""
    try:
        with open(path, "w", buffering=1) as f:
            for line in iter(pipe.readline, ""):
                f.write(line)
                f.flush()
    except (OSError, ValueError):
        pass
    finally:
        try:
            pipe.close()
        except OSError:
            pass


def read_tail(path, limit=TAIL_BYTES):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - limit))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


class SupervisedProcess:
    def __init__(self, argv, role, workdir, registry=None, env=None,
                 timeout=None, snapshot_path=None, log_prefix="child"):
        self.argv = [str(a) for a in argv]
        self.role = role
        self.workdir = str(workdir)
        self.registry = registry
        self.env = dict(env or os.environ)
        self.timeout = timeout
        self.snapshot_path = snapshot_path
        self.log_prefix = log_prefix
        self.proc = None
        self.stdout_path = None
        self.stderr_path = None
        self._threads = []
        self.started_at = None
        self._snapshot_note = None
        self._timed_out = False

    def start(self):
        self.stdout_path = os.path.join(self.workdir, f"{self.log_prefix}.{self.role}.out")
        self.stderr_path = os.path.join(self.workdir, f"{self.log_prefix}.{self.role}.err")
        env = dict(self.env)
        # Unbuffered on both the interpreter and the C library, otherwise a
        # killed child takes the last lines of its traceback with it.
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("PYTHONFAULTHANDLER", "1")
        self.started_at = time.monotonic()
        self.proc = subprocess.Popen(
            self.argv, cwd=self.workdir, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL, text=True, bufsize=1,
            start_new_session=True,
        )
        for pipe, path in ((self.proc.stdout, self.stdout_path),
                           (self.proc.stderr, self.stderr_path)):
            t = threading.Thread(target=_pump, args=(pipe, path, None), daemon=True)
            t.start()
            self._threads.append(t)
        if self.registry is not None:
            # Identity is final at fork: the kernel assigns starttime then and
            # never changes it, so the record is safe to take immediately.
            # Waiting for exec first is what lost fast-failing children - they
            # exited before register() could read /proc, and the evidence of a
            # worker that died in its first millisecond was thrown away.
            self.registry.register(self.proc.pid, self.role)
            # The argv label, unlike identity, is only right after execve.
            # Refreshing it is bounded and cosmetic: ownership never depends
            # on it.
            if self._await_exec():
                self.registry.refresh_cmd(self.proc.pid)
        return self.proc

    def _await_exec(self, timeout=5.0):
        """Wait until the child has replaced the parent's image, for the label.

        Between fork and execve the child still carries the parent's argv, so
        /proc/<pid>/cmdline reports the pytest (or agent) command that spawned
        it. Recording that string is harmless now that ownership is (pid,
        starttime); it only makes the report wrong. Waiting is therefore
        cosmetic and bounded - an exec that never happens costs 5 seconds and
        the child is still tracked correctly.

        argv equality is not a proof of exec either: a re-exec with identical
        arguments looks unchanged. That is precisely why nothing load-bearing
        is allowed to depend on this.
        """
        if self.proc is None:
            return False
        parent_cmd = _read_cmdline(os.getpid())
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            cmd = _read_cmdline(self.proc.pid)
            if cmd and cmd != parent_cmd:
                return True
            if self.proc.poll() is not None:
                return False
            time.sleep(0.005)
        return False

    def _group_signal(self, sig):
        try:
            os.killpg(self.proc.pid, sig)
            return True
        except (ProcessLookupError, PermissionError, OSError):
            return False

    def wait(self):
        if self.proc is None:
            raise RuntimeError("start() first")
        timed_out = self._timed_out
        terminated_by = "child"
        deadline = None if not self.timeout else self.started_at + self.timeout

        while True:
            rc = self.proc.poll()
            if rc is not None:
                break
            if deadline is not None and time.monotonic() > deadline:
                timed_out = True
                self._timed_out = True
                terminated_by = "supervisor:timeout"
                self._group_signal(signal.SIGTERM)
                grace_end = time.monotonic() + TIMEOUT_GRACE_S
                while time.monotonic() < grace_end and self.proc.poll() is None:
                    time.sleep(POLL_INTERVAL_S)
                if self.proc.poll() is None:
                    self._group_signal(signal.SIGKILL)
                rc = self.proc.wait()
                break
            time.sleep(POLL_INTERVAL_S)

        if timed_out:
            terminated_by = "supervisor:timeout"

        duration = time.monotonic() - self.started_at
        for t in self._threads:
            t.join(timeout=2.0)

        rc = self.proc.returncode
        signal_no = -rc if rc is not None and rc < 0 else None
        stderr_tail = read_tail(self.stderr_path)
        has_tb = "Traceback (most recent call last)" in stderr_tail

        # A child that installed a SIGTERM handler exits with 128+n instead of
        # dying of the signal, so the return code alone loses the cause. The
        # snapshot it wrote on the way out still names the signal.
        exited_via_handler = False
        snapshot_signal = None
        if self.snapshot_path:
            try:
                with open(self.snapshot_path) as f:
                    snap = json.load(f)
                snapshot_signal = snap.get("exit_signal")
                self._snapshot_note = {
                    "stage": snap.get("current_stage"),
                    "failure": snap.get("failure"),
                    "reason": snap.get("reason"),
                }
            except (OSError, ValueError):
                self._snapshot_note = None
        else:
            self._snapshot_note = None

        if signal_no is None and snapshot_signal and not timed_out and rc >= 128:
            signal_no = int(snapshot_signal)
            exited_via_handler = True

        if timed_out:
            kind = "timeout"
        elif rc == 0:
            kind = "exited"
        elif signal_no is not None:
            kind = "signalled"
        elif has_tb:
            kind = "python_error"
        elif rc is None:
            kind = "unknown"
        else:
            kind = "nonzero"

        info = ExitInfo(
            role=self.role,
            pid=self.proc.pid,
            pgid=self.proc.pid,
            returncode=rc,
            signal_no=signal_no,
            exit_kind=kind,
            # A signal we sent during cleanup is never reported as the fault.
            terminated_by=terminated_by,
            timed_out=timed_out,
            duration_s=round(duration, 3),
            stdout_path=self.stdout_path,
            stderr_path=self.stderr_path,
            has_traceback=has_tb,
            exited_via_handler=exited_via_handler,
            stderr_tail=stderr_tail[-2000:],
            snapshot_path=self.snapshot_path,
        )
        if self._snapshot_note:
            info.notes["snapshot"] = self._snapshot_note
        if self.registry is not None:
            check = self.registry.check(self.proc.pid)
            info.notes["ownership"] = check.as_dict() if check else None
        return info

    # -- teardown ---------------------------------------------------------
    def ensure_timeout(self):
        """Stop the child if its deadline has passed. Non-blocking.

        wait() enforces the timeout itself, but a caller that polls for exit
        would never reach wait() while the child is still alive, so the deadline
        has to be reachable from outside as well.
        """
        if (self.timeout and self.proc is not None
                and self.proc.poll() is None
                and time.monotonic() - self.started_at > self.timeout):
            self._timed_out = True
            self.terminate_group(grace=TIMEOUT_GRACE_S)
            return True
        return False

    def terminate_group(self, grace=None):
        """Stop the whole subtree. Returns True when nothing is left alive."""
        if self.proc is None:
            return True
        grace = TIMEOUT_GRACE_S if grace is None else grace
        self._group_signal(signal.SIGTERM)
        end = time.monotonic() + grace
        while time.monotonic() < end:
            if self.proc.poll() is not None:
                break
            time.sleep(POLL_INTERVAL_S)
        if self.proc.poll() is None:
            self._group_signal(signal.SIGKILL)
            try:
                self.proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                return False
        return True


def run_supervised(argv, role, workdir, registry=None, env=None, timeout=None,
                   snapshot_path=None, log_prefix="child"):
    """Start, wait, and report. Intended for tests and for the fake engine."""
    sp = SupervisedProcess(argv, role, workdir, registry=registry, env=env,
                           timeout=timeout, snapshot_path=snapshot_path,
                           log_prefix=log_prefix)
    try:
        sp.start()
    except OSError as e:
        return ExitInfo(role=role, pid=-1, pgid=None, returncode=None,
                        signal_no=None, exit_kind="spawn_failed",
                        terminated_by="child", timed_out=False, duration_s=0.0,
                        notes={"error": f"{type(e).__name__}: {e}"})
    return sp.wait()
