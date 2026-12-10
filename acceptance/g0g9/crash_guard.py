"""Stage-level crash evidence that survives the process.

When a worker dies inside profile_run the parent usually gets one line —
"WorkerProc initialization failed" — and everything about where it actually
stopped is gone. This keeps a running account of entered and left stages in a
file that is rewritten atomically after every transition, so a SIGKILL leaves
the last known position on disk and a SIGTERM still writes one final snapshot.

Two hard rules:
  * writes are atomic (tmp + fsync + replace), so a reader never sees half a file
  * the record names the failure that started it, not the signal we sent while
    cleaning up afterwards
"""
from __future__ import annotations

import json
import os
import signal
import time
import traceback
from dataclasses import dataclass, field


def atomic_write_json(path: str, payload) -> None:
    dirname = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(dirname, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


@dataclass
class StageEvent:
    name: str
    phase: str            # enter | exit | fail
    at: float
    dur_s: float | None = None
    ok: bool | None = None
    error: str | None = None
    meta: dict = field(default_factory=dict)

    def as_dict(self):
        d = {"name": self.name, "phase": self.phase, "at": round(self.at, 3)}
        if self.dur_s is not None:
            d["dur_s"] = round(self.dur_s, 3)
        if self.ok is not None:
            d["ok"] = self.ok
        if self.error:
            d["error"] = self.error
        if self.meta:
            d["meta"] = self.meta
        return d


class CrashGuard:
    """Append-only stage log with an atomically rewritten snapshot."""

    def __init__(self, path: str, extra=None, clock=time.time):
        self.path = path
        self.clock = clock
        self.events: list[StageEvent] = []
        self.notes: dict = {}
        self.current: str | None = None
        self.started_at = clock()
        self.extra = dict(extra or {})
        self.installed = False
        self.exit_signal: int | None = None
        self.failure: str | None = None

    # -- stage tracking ---------------------------------------------------
    def enter(self, name: str, **meta) -> float:
        self.current = name
        self.events.append(StageEvent(name, "enter", self.clock(), meta=meta))
        self.snapshot()
        return self.clock()

    def exit(self, name: str, ok=True, started_at=None, error=None, **meta):
        dur = None if started_at is None else self.clock() - started_at
        self.events.append(StageEvent(name, "exit", self.clock(), dur_s=dur,
                                      ok=ok, error=error, meta=meta))
        if self.current == name:
            self.current = None
        self.snapshot()
        return dur

    def fail(self, name: str, exc, started_at=None, **meta):
        dur = None if started_at is None else self.clock() - started_at
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        self.failure = f"{type(exc).__name__}: {exc}"
        self.events.append(StageEvent(name, "fail", self.clock(), dur_s=dur,
                                      ok=False, error=self.failure,
                                      meta={**meta, "traceback": tb[-3000:]}))
        if self.current == name:
            self.current = None
        self.snapshot()
        return dur

    def note(self, key: str, value):
        self.notes[key] = value
        self.snapshot()

    # -- snapshot ---------------------------------------------------------
    def payload(self, reason: str | None = None):
        return {
            "pid": os.getpid(),
            "started_at": round(self.started_at, 3),
            "updated_at": round(self.clock(), 3),
            "current_stage": self.current,
            "failure": self.failure,
            "exit_signal": self.exit_signal,
            "reason": reason,
            "stages": [e.as_dict() for e in self.events],
            "notes": self.notes,
            "extra": self.extra,
        }

    def snapshot(self, reason: str | None = None) -> None:
        try:
            atomic_write_json(self.path, self.payload(reason))
        except OSError:
            # Evidence capture must never become the reason a run dies.
            pass

    def load(self):
        try:
            with open(self.path) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    # -- signal handling --------------------------------------------------
    def _handler(self, signum, _frame):
        self.exit_signal = signum
        self.snapshot(reason=f"signal:{signum}")
        os._exit(128 + signum)

    def install(self, signals=(signal.SIGTERM, signal.SIGINT, signal.SIGHUP)):
        for s in signals:
            try:
                signal.signal(s, self._handler)
            except (OSError, ValueError):
                pass
        self.installed = True
        return self

    # -- reporting --------------------------------------------------------
    def failed_stage(self):
        for e in reversed(self.events):
            if e.phase == "fail":
                return e.name
        return None

    def summary(self):
        entered = [e.name for e in self.events if e.phase == "enter"]
        finished = [e.name for e in self.events if e.phase == "exit"]
        durs = {e.name: e.dur_s for e in self.events
                if e.phase in ("exit", "fail") and e.dur_s is not None}
        # A stage that failed is not a completed stage, even though it has a
        # duration; reporting it as both hides which one actually broke.
        return {
            "completed_stages": [n for n in entered if n in finished],
            "current_stage": self.current,
            "failed_stage": self.failed_stage(),
            "failure": self.failure,
            "durations": {k: round(v, 3) for k, v in durs.items()},
            "exit_signal": self.exit_signal,
        }
