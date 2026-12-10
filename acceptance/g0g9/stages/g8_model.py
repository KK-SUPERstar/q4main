"""G8 - full model load at TP2 plus one decoder layer forward.

Loading 105 GiB is the expensive step, so it runs in its own process group with
a generous deadline. Three things were added after the last card run could not
explain its own failure:

  * the probe is now launched through ProcSupervisor, so it gets its own
    process group, independent stdout/stderr files, and an exit classified as
    child-fault versus supervisor-timeout instead of a bare return code
  * the probe's workers are started with the stage instrument active, which
    names the exact function inside profile_run that broke
  * the report quotes both the probe phase and the worker stage, so a failure
    reads "PROFILE_RUN / _dummy_run" rather than "engine initialization failed"

A05 injection: the probe is launched through the explicit bootstrap
(``python -m bootstrap --entry <probe>``), which calls ``instrument.install()``
inside the child before any vllm target module is imported. sitecustomize stays
on PYTHONPATH as a fallback only; see ``probe_hooks/bootstrap.py`` and
``acceptance/reports/spawn_audit.md``.
"""
from __future__ import annotations

import json
import os
import time

from ..base import Context, Stage, StageResult
from .. import serve_config
from ..instrument import deepest_stage
from ..proc_supervisor import SupervisedProcess

LOAD_TIMEOUT = 2400.0
HOOKS = os.path.join("acceptance", "g0g9", "probe_hooks")


def bootstrap_argv(py: str, entry, extra=()) -> list[str]:
    """Launch `entry` through the explicit bootstrap.

    Keyword-only `extra` mirrors the historical regression guard: a positional
    misuse would silently drop the bootstrap flags and re-enable the old
    no-op-at-entry failure mode.
    """
    return [str(py), "-m", "bootstrap", "--entry", str(entry)] + list(extra)


def probe_env(ctx: Context, trace_dir) -> dict:
    """Environment for the probe and every worker it spawns.

    PYTHONPATH is composed rather than replaced: probe_hooks has to come first
    so the ``bootstrap`` module and the sitecustomize fallback are both
    importable, the repo has to be importable from the spawned interpreter, and
    the existing site-packages entry must survive.
    """
    env = dict(os.environ)
    serve_config.apply_env(env)

    parts = [str(ctx.repo / HOOKS), str(ctx.repo)]
    sp = serve_config.site_packages(str(ctx.repo.parent))
    if sp:
        parts.append(sp)
    old = env.get("PYTHONPATH")
    if old:
        parts.append(old)
    env["PYTHONPATH"] = os.pathsep.join(parts)

    env["Q4_TRACE_DIR"] = str(trace_dir)
    env["Q4_REPO"] = str(ctx.repo)
    return env


def ensure_trace_dir(trace_dir) -> str:
    """Create the trace dir and prove it is writable.

    Returns a readable error message when it cannot be used; the stage fails
    explicitly instead of letting an unwritable trace dir turn into a silent
    missing-evidence run.
    """
    try:
        os.makedirs(trace_dir, exist_ok=True)
        probe = os.path.join(str(trace_dir), ".write-probe")
        with open(probe, "w") as f:
            f.write("ok")
        os.remove(probe)
        return ""
    except OSError as e:
        return f"trace dir {trace_dir!r} not writable: {type(e).__name__}: {e}"


def attribute(snapshot_path: str, trace_dir: str) -> dict:
    """Name the failing stage from the probe snapshot and the worker traces.

    The snapshot says which probe phase was open; the traces say which worker
    function was running underneath it. Both are reported, because a probe can
    die in LLM_INIT while the actual fault is three frames down in _dummy_run.
    """
    out = {"probe_stage": None, "probe_failure": None,
           "worker_stage": None, "worker_error": None,
           "worker_pid": None, "traces": 0}

    try:
        with open(snapshot_path) as f:
            snap = json.load(f)
    except (OSError, ValueError):
        snap = None

    if snap:
        out["probe_stage"] = snap.get("current_stage")
        out["probe_failure"] = snap.get("failure")
        out["probe_exit_signal"] = snap.get("exit_signal")
        for e in reversed(snap.get("stages", [])):
            if e.get("phase") == "fail":
                out["probe_stage"] = e.get("name")
                out["probe_failure"] = e.get("error")
                break

    try:
        names = sorted(n for n in os.listdir(trace_dir) if n.endswith(".jsonl"))
    except OSError:
        names = []

    deepest = None
    for n in names:
        out["traces"] += 1
        d = deepest_stage(os.path.join(trace_dir, n))
        # Prefer a trace that actually recorded a failure.
        if d.get("error"):
            deepest = d
            break
        if deepest is None and d.get("stage"):
            deepest = d

    if deepest:
        out["worker_stage"] = deepest.get("failed") or deepest.get("stage")
        out["worker_error"] = deepest.get("error")
        out["worker_pid"] = deepest.get("pid")
    return out


class G8Model(Stage):
    id = "G8"
    title = "TP2 model load and single decoder layer forward"
    requires_gpu = True
    timeout_s = 2600.0

    def run(self, ctx: Context) -> StageResult:
        t0 = time.time()
        ev = ctx.evidence_dir(self.id)
        script = ctx.repo / "acceptance" / "g0g9" / "procs" / "model_probe.py"
        if not script.is_file():
            return self.fail(t0, f"probe script missing: {script}", {}, str(ev))

        out = ev / "model.json"
        snap = ev / "probe.snapshot.json"
        trace_dir = ev / "traces"
        trace_err = ensure_trace_dir(trace_dir)
        if trace_err:
            return self.fail(t0, trace_err, {}, str(ev))

        probe_args = [
            "--model", str(ctx.model_dir),
            "--tp", str(serve_config.TP),
            "--max-len", str(serve_config.MAX_MODEL_LEN),
            "--port", str(ctx.port),
            "--out", str(out),
            "--snapshot", str(snap),
        ]
        cmd = bootstrap_argv(ctx.py, script, probe_args)
        (ev / "cmd.txt").write_text(" ".join(cmd))

        sp = SupervisedProcess(cmd, role="model", workdir=str(ev),
                               env=probe_env(ctx, trace_dir),
                               timeout=LOAD_TIMEOUT,
                               snapshot_path=str(snap), log_prefix="model")
        sp.start()
        info = sp.wait().as_dict()
        attr = attribute(str(snap), str(trace_dir))

        metrics = {"exit": info, "attribution": attr,
                   "stdout": sp.stdout_path, "stderr": sp.stderr_path}
        (ev / "attribution.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False))

        where = _where(attr)

        if info.get("exit_kind") != "exited":
            return self.fail(
                t0,
                f"probe did not exit on its own ({info.get('exit_kind')}, "
                f"terminated_by={info.get('terminated_by')}) at {where}",
                metrics, str(ev))

        if not out.is_file():
            tail = ""
            try:
                tail = (ev / "model.model.err").read_text()[-1500:]
            except OSError:
                pass
            return self.fail(
                t0,
                f"probe produced no JSON (rc={info.get('returncode')}) at "
                f"{where}; stderr tail: {tail}",
                metrics, str(ev))

        data = json.loads(out.read_text())
        (ev / "model_summary.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False))
        metrics["probe"] = data

        status = data.get("status")
        if status == "refused":
            return self.fail(t0, f"admission refused at {where}: "
                                 f"{data.get('reason')}", metrics, str(ev))
        if status != "ok":
            return self.fail(
                t0,
                f"status={status} at {where} {data.get('error', '')} "
                f"mode={data.get('layer_mode')}",
                metrics, str(ev))
        if not data.get("layer_finite"):
            return self.fail(t0, f"layer output non-finite at {where}",
                             metrics, str(ev))

        return self.ok(
            t0,
            f"loaded {data.get('num_layers')} layers in {data.get('load_s')}s, "
            f"layer0 via '{data.get('layer_mode')}' "
            f"{data.get('layer_ms')}ms, finite, dtype={data.get('dtype')}, "
            f"util={data.get('gpu_memory_utilization')}",
            metrics, str(ev))


def _where(attr: dict) -> str:
    probe = attr.get("probe_stage") or "unknown"
    worker = attr.get("worker_stage")
    if worker and worker != probe:
        return f"{probe} -> {worker}"
    return probe
