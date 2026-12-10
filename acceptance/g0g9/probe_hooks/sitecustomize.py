"""Fallback worker-side stage tracing, activated by Q4_TRACE_DIR.

**Status (A05): fallback only.** The primary injection path is the explicit
bootstrap (`probe_hooks/bootstrap.py`), which the worker entry is launched
through and which also re-runs on a multiprocessing spawn re-entry. This module
stays on as a backstop for spawned processes the explicit bootstrap cannot
reach directly; it shares the finder/loader in `acceptance.g0g9.instrument`, so
the two routes never double-wrap a target.

This directory is on PYTHONPATH for the probe and for every process the probe
spawns, so the interpreter imports this module during startup - before vllm
exists. With Q4_TRACE_DIR unset nothing is installed, so inheriting this path
changes nothing for any other process that happens to see it.

Disable this fallback explicitly with ``Q4_DISABLE_SITECUSTOMIZE=1``; the
acceptance tests use that to prove the explicit bootstrap produces markers on
its own.
"""
from __future__ import annotations

import os
import sys


def _boot():
    # Explicit opt-out: the sitecustomize route must stay out of the way when
    # the harness is proving the explicit bootstrap alone.
    if os.environ.get("Q4_DISABLE_SITECUSTOMIZE", "") not in (
            "", "0", "false", "False", "FALSE", "off", "OFF"):
        return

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

    instrument.bootstrap_install(source="sitecustomize")


_boot()
