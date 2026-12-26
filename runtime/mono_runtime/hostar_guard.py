"""Low-overhead Host AR failure guard for FULL graph decode.

The Host AR kernel publishes per-rank timeout / peer-error words into a
host-pinned shared page.  During FULL CUDA graph replay the Python layer
forward is not executed, so the communicator's ``check_errors()`` helper is
never reached by the normal runtime path.  This module runs a tiny daemon
watcher on the worker process that reads only the shared error page (no CUDA
synchronisation, no stream query), and converts any published error into a
stored ``HostArCommError``.  The runner hooks call :meth:`before_step` and
:meth:`after_step` around execute/sample, so the stored error is raised
before another step is launched or a sampled result is returned.

The watcher never retries or switches a single rank to RCCL: it invokes
``comm.check_errors()`` once, which poisons the communicator and records the
failure detail.  All polling is non-blocking and bounded to a host read.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from typing import Callable, Optional

_TRUE = {"1", "true", "yes", "on"}


_ACTIVE_LOCK = threading.Lock()
_ACTIVE_COMM = None


def register_comm(comm):
    """Explicitly publish the active HostArComm for the watcher thread.

    q4_mono_layer may be imported as either ``mono_runtime.q4_mono_layer`` or
    top-level ``q4_mono_layer`` depending on PYTHONPATH; registering avoids
    relying on module identity.
    """
    global _ACTIVE_COMM
    if comm is None or getattr(comm, "name", "") != "hostar":
        return
    with _ACTIVE_LOCK:
        _ACTIVE_COMM = comm


def clear_registered_comm(comm=None):
    global _ACTIVE_COMM
    with _ACTIVE_LOCK:
        if comm is None or _ACTIVE_COMM is comm:
            _ACTIVE_COMM = None


def get_registered_comm():
    with _ACTIVE_LOCK:
        return _ACTIVE_COMM


def _comm_from_qml(qml):
    rt = getattr(qml, "_RUNTIME", None)
    comm = getattr(rt, "comm", None) if rt is not None else None
    if comm is not None and getattr(comm, "name", "") == "hostar":
        return comm
    return None


def _default_comm_getter():
    comm = get_registered_comm()
    if comm is not None:
        return comm
    # Fallbacks for unit tests and early import orders.  Do not import the
    # module if it has not been loaded yet; the watcher retries.
    for name in ("mono_runtime.q4_mono_layer", "q4_mono_layer"):
        qml = sys.modules.get(name)
        if qml is not None:
            comm = _comm_from_qml(qml)
            if comm is not None:
                return comm
    for qml in list(sys.modules.values()):
        try:
            mname = getattr(qml, "__name__", "")
        except Exception:
            continue
        if mname.endswith("q4_mono_layer"):
            comm = _comm_from_qml(qml)
            if comm is not None:
                return comm
    return None


class HostArStepGuard:
    """Daemon host-page watcher plus per-step exception checkpoint."""

    def __init__(
        self,
        *,
        enabled: Optional[bool] = None,
        comm_getter: Optional[Callable[[], object]] = None,
        poll_interval_s: Optional[float] = None,
        log: Optional[Callable[..., None]] = None,
        start_thread: bool = True,
    ):
        if enabled is None:
            enabled = os.environ.get("Q4_MONO_COMM_GUARD", "0").strip().lower() in _TRUE
        if poll_interval_s is None:
            try:
                poll_interval_s = max(
                    0.001, float(os.environ.get("Q4_MONO_COMM_GUARD_POLL_MS", "5")) / 1000.0
                )
            except Exception:
                poll_interval_s = 0.005
        self.enabled = bool(enabled)
        self.poll_interval_s = float(poll_interval_s)
        self._comm_getter = comm_getter or _default_comm_getter
        self._log = log
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._error: Optional[BaseException] = None
        self._armed = False
        self._polls = 0
        self._bad_reads = 0
        self._error_logged = False
        if start_thread and self.enabled:
            self.start()

    def _emit(self, event: str, **kw):
        if self._log is None:
            return
        try:
            self._log(event, **kw)
        except Exception:
            pass

    def start(self):
        if not self.enabled or self._thread is not None:
            return
        t = threading.Thread(target=self._watch, name="q4-hostar-guard", daemon=True)
        self._thread = t
        t.start()

    def _watch(self):
        while not self._stop.is_set():
            try:
                comm = self._comm_getter()
            except Exception:
                comm = None
            if comm is None:
                time.sleep(0.02)
                continue
            if not self._armed:
                self._armed = True
                self._emit(
                    "hostar_guard_armed",
                    backend=getattr(comm, "name", "unknown"),
                    poll_ms=int(self.poll_interval_s * 1000),
                )
            try:
                errs = comm.errors_host()
                self._polls += 1
                if self._polls == 1:
                    self._emit("hostar_guard_polling", backend=getattr(comm, "name", "unknown"))
                bad = []
                for tag in ("local", "peer"):
                    e = errs.get(tag, {})
                    if int(e.get("code", 0)) != 0:
                        bad.append(dict(tag=tag, **{k: e.get(k) for k in ("rank", "code", "gen")}))
                if bad:
                    try:
                        comm.check_errors()
                    except BaseException as exc:  # expected HostArCommError
                        with self._lock:
                            if self._error is None:
                                self._error = exc
                        self._emit(
                            "hostar_guard_error",
                            error=str(exc),
                            detail=bad,
                            polls=self._polls,
                            failed=bool(getattr(comm, "failed", False)),
                        )
                        return
                    # Defensive: nonzero error word but check_errors did not raise.
                    exc = RuntimeError(
                        f"Host AR error word published but check_errors did not raise: {bad}"
                    )
                    with self._lock:
                        if self._error is None:
                            self._error = exc
                    self._emit("hostar_guard_error", error=str(exc), detail=bad)
                    return
            except Exception as exc:
                self._bad_reads += 1
                if self._bad_reads == 1:
                    self._emit("hostar_guard_read_error", error=str(exc))
            self._stop.wait(self.poll_interval_s)

    def check(self):
        with self._lock:
            err = self._error
        if err is not None:
            raise err

    def before_step(self):
        self.check()

    def after_step(self):
        self.start()
        self.check()

    def stats(self):
        with self._lock:
            has_error = self._error is not None
            error = str(self._error) if has_error else None
        return {
            "enabled": self.enabled,
            "armed": self._armed,
            "polls": self._polls,
            "bad_reads": self._bad_reads,
            "has_error": has_error,
            "error": error,
            "alive": bool(self._thread is not None and self._thread.is_alive()),
        }
