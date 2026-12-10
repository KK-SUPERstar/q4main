"""Stage instrumentation for functions that fail inside a spawned worker.

determine_available_memory and profile_run execute in a worker process. When
one of them dies the engine reports a single line - "Engine core initialization
failed" - and the position inside the call is gone. These wrappers record
enter/exit/fail plus duration into an append-only NDJSON file that is flushed
and fsynced per record, so a SIGKILL still leaves the last stage on disk.

profile_run calls _dummy_run, and _dummy_run is where the model forward
actually runs. Instrumenting both is what turns "it died in profile_run" into
"it died in _dummy_run, entered from profile_run, after N ms".

Evidence capture must never become the reason a run dies, so a failed write is
counted, not raised - the same rule crash_guard follows.
"""
from __future__ import annotations

import json
import os
import time
import traceback
from contextlib import contextmanager

MARKER = "__q4_stage__"

# module -> [(class, attribute, stage name)]
# Names come from vllm 0.32.0 as installed in venv310; the worker-side path is
# init_device -> load_model -> determine_available_memory -> profile_run
# -> _dummy_run, then initialize_from_config and compile_or_warm_up_model.
TARGETS = {
    # The worker class is `Worker` in vllm 0.32.0; there is no `GPUWorker`
    # symbol in this module. Verified against the installed source.
    "vllm.v1.worker.gpu_worker": [
        ("Worker", "init_device", "INIT_DEVICE"),
        ("Worker", "load_model", "LOAD_MODEL"),
        ("Worker", "determine_available_memory", "PROFILE_RUN"),
        ("Worker", "initialize_from_config", "INIT_KV_CACHE"),
        ("Worker", "compile_or_warm_up_model", "COMPILE_WARMUP"),
    ],
    "vllm.v1.worker.gpu_model_runner": [
        ("GPUModelRunner", "profile_run", "PROFILE_RUN_BODY"),
        ("GPUModelRunner", "_dummy_run", "DUMMY_RUN"),
        ("GPUModelRunner", "capture_model", "CAPTURE_MODEL"),
    ],
}


class JsonlSink:
    """Append-only record file; every record is on disk before write returns."""

    def __init__(self, path: str):
        self.path = path
        self.errors = 0
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            try:
                os.makedirs(parent, exist_ok=True)
            except OSError:
                pass

    def write(self, record: dict) -> None:
        try:
            with open(self.path, "a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
        except OSError:
            self.errors += 1


def wrap(fn, stage_name, sink, clock=time.time):
    """Return fn wrapped so each call is recorded. Idempotent."""
    if getattr(fn, MARKER, False):
        return fn

    def wrapper(*a, **kw):
        pid = os.getpid()
        t0 = clock()
        sink.write({"stage": stage_name, "phase": "enter",
                    "at": round(t0, 3), "pid": pid})
        try:
            out = fn(*a, **kw)
        except BaseException as e:
            t1 = clock()
            sink.write({"stage": stage_name, "phase": "fail",
                        "at": round(t1, 3), "dur_s": round(t1 - t0, 3),
                        "pid": pid, "error": f"{type(e).__name__}: {e}",
                        "traceback": traceback.format_exc()[-2000:]})
            raise
        t1 = clock()
        sink.write({"stage": stage_name, "phase": "exit",
                    "at": round(t1, 3), "dur_s": round(t1 - t0, 3), "pid": pid})
        return out

    wrapper.__name__ = getattr(fn, "__name__", stage_name)
    wrapper.__qualname__ = getattr(fn, "__qualname__", stage_name)
    wrapper.__doc__ = getattr(fn, "__doc__", None)
    wrapper.__wrapped__ = fn
    setattr(wrapper, MARKER, True)
    return wrapper


def install(cls, attr, stage_name, sink):
    """Patch cls.attr in place. Returns True only when something changed."""
    fn = getattr(cls, attr, None)
    if fn is None or getattr(fn, MARKER, False):
        return False
    setattr(cls, attr, wrap(fn, stage_name, sink))
    return True


def install_module(module, sink):
    """Patch every target this module defines. Returns the qualified names."""
    patched = []
    for cls_name, attr, stage_name in TARGETS.get(module.__name__, ()):
        cls = getattr(module, cls_name, None)
        if cls is None:
            continue
        if install(cls, attr, stage_name, sink):
            patched.append(f"{cls_name}.{attr}")
    return patched


@contextmanager
def stage(guard, name, **meta):
    """Enter/exit/fail around a block, recorded on a CrashGuard."""
    t = guard.enter(name, **meta)
    try:
        yield
    except BaseException as e:
        guard.fail(name, e, started_at=t)
        raise
    else:
        guard.exit(name, started_at=t)


def records(path, limit=400):
    """Up to `limit` newest records from a trace file."""
    try:
        with open(path, "r") as f:
            lines = f.read().splitlines()
    except OSError:
        return []
    out = []
    for line in lines[-limit:]:
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def deepest_stage(path):
    """Where a worker actually was, and where it broke.

    Nesting matters, so file order alone is not enough: when `_dummy_run`
    raises, every enclosing stage records the same exception on the way out, and
    the last line is the outermost one. Depth is replayed from the enter/exit
    pairs and the failing stage with the greatest depth wins.

    Depth is tracked **per pid**. A shared trace file can carry several workers
    interleaved - concurrent faults interleave by definition - and a single
    running counter would attribute one worker's nesting to another's.

    `exited` is False when a pid entered stages and never recorded a fail or an
    exit: that is what SIGKILL, a segfault, or any death that skips the handler
    looks like afterwards, and it is a finding rather than a missing record.
    """
    recs = records(path)
    if not recs:
        return {"stage": None, "phase": None, "failed": None,
                "error": None, "dur_s": None, "pid": None, "exited": False}

    depth = {}
    deepest = {}          # pid -> (depth, record)
    failed = {}           # pid -> (depth, record)
    exited = set()
    order = []
    for r in recs:
        pid = r.get("pid")
        if pid not in order:
            order.append(pid)
        phase = r.get("phase")
        if phase == "enter":
            depth[pid] = depth.get(pid, 0) + 1
            if depth[pid] > deepest.get(pid, (0, None))[0]:
                deepest[pid] = (depth[pid], r)
        else:
            if phase in ("fail", "exit"):
                exited.add(pid)
            if phase == "fail":
                if depth.get(pid, 0) > failed.get(pid, (-1, None))[0]:
                    failed[pid] = (depth.get(pid, 0), r)
            depth[pid] = max(0, depth.get(pid, 0) - 1)

    # The process that broke is the one with a failure; otherwise the deepest
    # stage anyone reached, preferring the pid that appears last.
    pid = None
    if failed:
        pid = max(failed, key=lambda p: (failed[p][0], order.index(p)))
    elif deepest:
        pid = max(deepest, key=lambda p: (deepest[p][0], order.index(p)))

    d = deepest.get(pid, (0, None))[1]
    f = failed.get(pid, (0, None))[1]
    return {
        "stage": d.get("stage") if d else None,
        "phase": d.get("phase") if d else None,
        "failed": f.get("stage") if f else None,
        "error": f.get("error") if f else None,
        "dur_s": f.get("dur_s") if f else (d.get("dur_s") if d else None),
        "pid": pid,
        "exited": pid in exited if pid is not None else False,
    }

