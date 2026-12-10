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

Injection model (A05)
--------------------
There are two ways the worker-side hook can land in a subprocess:

  * **explicit bootstrap** - the worker entry is launched through
    `probe_hooks/bootstrap.py`, which calls :func:`bootstrap_install` before
    the entry imports any vllm target module. The same module-level call also
    runs again on a multiprocessing *spawn* re-entry, when the child re-imports
    this module as ``__mp_main__``.
  * **sitecustomize fallback** - `probe_hooks/sitecustomize.py` runs at
    interpreter startup and calls :func:`bootstrap_install` as a backstop for
    spawned processes the explicit bootstrap cannot reach directly. It can be
    switched off with ``Q4_DISABLE_SITECUSTOMIZE=1`` to prove the explicit
    path works on its own.

Both routes share the finder/loader defined here, and installation is
idempotent: a target is wrapped at most once per process.
"""
from __future__ import annotations

import importlib.abc
import json
import os
import sys
import time
import traceback
from contextlib import contextmanager

MARKER = "__q4_stage__"
BOOTSTRAP_STAGE = "__BOOTSTRAP__"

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

# -- process-wide install state (idempotent) -----------------------------
_sink = None
_finder = None
_sources: list[str] = []


def sitecustomize_disabled() -> bool:
    """True when the sitecustomize fallback has been switched off explicitly."""
    return os.environ.get("Q4_DISABLE_SITECUSTOMIZE", "") not in (
        "", "0", "false", "False", "FALSE", "off", "OFF")


def _repo_root() -> str | None:
    """Repository root from Q4_REPO, or probed relative to this file."""
    repo = os.environ.get("Q4_REPO")
    if repo and os.path.isdir(repo):
        return repo
    # instrument.py -> g0g9 -> acceptance -> repo root
    root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    if os.path.isdir(os.path.join(root, "acceptance")):
        return root
    return None


def _ensure_repo_on_path(repo: str | None) -> None:
    if repo and repo not in sys.path:
        sys.path.insert(0, repo)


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


class _TargetLoader(importlib.abc.Loader):
    """Wrap a target module after the inner loader has executed it."""

    def __init__(self, inner, fullname, sink):
        self._inner = inner
        self._fullname = fullname
        self._sink = sink

    def create_module(self, spec):
        fn = getattr(self._inner, "create_module", None)
        return fn(spec) if fn is not None else None

    def exec_module(self, module):
        self._inner.exec_module(module)
        try:
            install_module(module, self._sink)
        except Exception:
            # Tracing must never stop the worker from starting.
            pass


class _TargetFinder(importlib.abc.MetaPathFinder):
    """meta_path hook that wraps the vllm worker modules on first import."""

    def __init__(self, sink):
        self._sink = sink

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in TARGETS:
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                break
        else:
            return None
        if spec.loader is not None:
            spec.loader = _TargetLoader(spec.loader, fullname, self._sink)
        return spec


def install_hook(sink, source: str) -> list[str]:
    """Install the meta-path finder once; record which source installed it.

    Returns the ordered list of sources that have installed the hook in this
    process. Repeated calls do not add a second finder or re-wrap targets.
    """
    global _finder, _sink
    if _finder is None:
        _finder = _TargetFinder(sink)
        sys.meta_path.insert(0, _finder)
        _sink = sink
    if source not in _sources:
        _sources.append(source)
    sink.write({
        "stage": BOOTSTRAP_STAGE, "phase": "install",
        "source": source, "pid": os.getpid(),
        "python": sys.executable,
        "argv0": sys.argv[0] if sys.argv else None,
        "sources": list(_sources),
        "at": round(time.time(), 3),
    })
    return list(_sources)


def bootstrap_install(source: str = "explicit"):
    """Entry used by the explicit bootstrap, worker entry and spawn re-entry.

    Resolves the repository, puts it on ``sys.path``, builds the per-pid sink
    and installs the hook **before** the vllm target modules are imported.

    Returns the sink, or ``None`` when tracing is off (no ``Q4_TRACE_DIR``) or
    the source is the sitecustomize fallback and it has been disabled.
    """
    if source == "sitecustomize" and sitecustomize_disabled():
        return None
    trace_dir = os.environ.get("Q4_TRACE_DIR")
    if not trace_dir:
        return None
    _ensure_repo_on_path(_repo_root())
    sink = JsonlSink(os.path.join(trace_dir, "stages-%d.jsonl" % os.getpid()))
    install_hook(sink, source)
    return sink


def _scan_pth_files() -> list[dict]:
    """.pth files on sys.path that execute code (``import`` lines)."""
    out = []
    seen = set()
    for entry in sys.path:
        if not entry or entry in seen:
            continue
        seen.add(entry)
        try:
            pth_dir = os.path.abspath(entry)
            for name in os.listdir(pth_dir):
                if not name.endswith(".pth"):
                    continue
                p = os.path.join(pth_dir, name)
                try:
                    with open(p) as f:
                        lines = f.read().splitlines()
                except OSError:
                    continue
                imports = [ln for ln in lines if ln.strip().startswith("import")]
                if imports:
                    out.append({"path": p, "import_lines": imports})
        except OSError:
            continue
    return out


def audit_dump() -> dict:
    """Subprocess identity snapshot for the spawn audit report."""
    main_mod = sys.modules.get("__main__")
    main_file = getattr(main_mod, "__file__", None)
    main_name = getattr(main_mod, "__spec__", None)
    main_name = getattr(main_name, "name", None) if main_name else None
    try:
        import sitecustomize  # type: ignore
        sc_file = getattr(sitecustomize, "__file__", None)
    except Exception:
        sc_file = None
    return {
        "pid": os.getpid(),
        "sys_executable": sys.executable,
        "argv0": sys.argv[0] if sys.argv else None,
        "argv": list(sys.argv),
        "PYTHONPATH": os.environ.get("PYTHONPATH"),
        "sys_path_head": list(sys.path[:3]),
        "sys_path_all": list(sys.path),
        "installed_sources": list(_sources),
        "sitecustomize_disabled": sitecustomize_disabled(),
        "sitecustomize_file": sc_file,
        "main_module_name": main_name,
        "main_module_file": main_file,
        "pth_with_import": _scan_pth_files(),
        "cwd": os.getcwd(),
    }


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
