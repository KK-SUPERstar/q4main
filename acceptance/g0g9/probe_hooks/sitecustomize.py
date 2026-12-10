"""Worker-side stage tracing, activated by Q4_TRACE_DIR.

This directory is on PYTHONPATH for the probe and for every process the probe
spawns, so the interpreter imports this module during startup - before vllm
exists. It therefore patches nothing directly. It installs an import hook that
wraps the worker modules when, and only when, they are actually loaded.

With Q4_TRACE_DIR unset nothing is installed, so inheriting this path changes
nothing for any other process that happens to see it. That property matters:
the same PYTHONPATH is used by pytest and by the acceptance runner.

Q4_REPO points at the repository root, which is needed because the hook has to
import acceptance.g0g9.instrument from inside the spawned interpreter.
"""
from __future__ import annotations

import importlib.abc
import os
import sys

_patched = []


def _boot():
    trace_dir = os.environ.get("Q4_TRACE_DIR")
    if not trace_dir:
        return
    repo = os.environ.get("Q4_REPO")
    if repo and repo not in sys.path:
        sys.path.insert(0, repo)
    try:
        from acceptance.g0g9 import instrument
    except Exception:
        return

    sink = instrument.JsonlSink(
        os.path.join(trace_dir, "stages-%d.jsonl" % os.getpid()))

    class _Loader(importlib.abc.Loader):
        def __init__(self, inner, fullname):
            self._inner = inner
            self._fullname = fullname

        def create_module(self, spec):
            fn = getattr(self._inner, "create_module", None)
            return fn(spec) if fn is not None else None

        def exec_module(self, module):
            self._inner.exec_module(module)
            try:
                instrument.install_module(module, sink)
                _patched.append(self._fullname)
            except Exception:
                # Tracing must never stop the worker from starting.
                pass

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname not in instrument.TARGETS:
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
                spec.loader = _Loader(spec.loader, fullname)
            return spec

    sys.meta_path.insert(0, _Finder())


_boot()
