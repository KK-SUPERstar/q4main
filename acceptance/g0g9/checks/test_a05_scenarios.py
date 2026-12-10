"""A05 scenario + entry-parameter regression tests.

Coverage:

  * Explicit bootstrap produces markers with the sitecustomize fallback off,
    and the two routes together never double-wrap a target or duplicate stage
    records.
  * Six fault scenarios through `instrument.deepest_stage`:
      1. nested exception propagation
      2. multi-worker concurrency
      3. SIGKILL
      4. SIGSEGV
      5. silent disappearance (entered, no normal exit event)
      6. concurrent faults (two workers failing at different depths)
  * Entry parameter regressions: missing required arg, illegal value, bad
    bootstrap entry, unwritable trace dir. Each must fail loudly with a
    readable message; none may be swallowed. These are assertion-strengthening
    guards, not loosened tolerances.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[3]
HOOKS = REPO / "acceptance" / "g0g9" / "probe_hooks"
WORKER_PROBE = REPO / "acceptance" / "g0g9" / "procs" / "worker_probe.py"

# Minimal stand-in with the same layout as the installed vllm. It exists only
# to exercise the hook; it deliberately raises the way profile_run would.
_STANDIN = {
    "vllm/__init__.py": "__version__ = '0.32.0-standin'\n",
    "vllm/v1/__init__.py": "",
    "vllm/v1/worker/__init__.py": "",
    "vllm/v1/worker/gpu_worker.py": '''
class Worker:
    def init_device(self):
        return "dev"

    def load_model(self):
        return "loaded"

    def determine_available_memory(self):
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner
        self.model_runner = GPUModelRunner()
        return self.model_runner.profile_run()

    def initialize_from_config(self, cfg):
        return cfg

    def compile_or_warm_up_model(self):
        return 0.0
''',
    "vllm/v1/worker/gpu_model_runner.py": '''
class GPUModelRunner:
    def profile_run(self):
        return self._dummy_run(is_profile=True)

    def _dummy_run(self, is_profile=False):
        raise RuntimeError("gdn prefill kernel failed")

    def capture_model(self):
        return 0
''',
}

CHILD_PROBE = r"""
import json, os, sys
from acceptance.g0g9 import instrument
import vllm.v1.worker.gpu_worker as gw
import vllm.v1.worker.gpu_model_runner as mr
out = {}
for mod, spec in instrument.TARGETS.items():
    m = sys.modules[mod]
    for cls, attr, _ in spec:
        c = getattr(m, cls, None)
        fn = getattr(c, attr, None) if c is not None else None
        out["%s.%s" % (cls, attr)] = bool(
            fn is not None and getattr(fn, instrument.MARKER, False))
if os.environ.get("Q4_CALL_ONE"):
    try:
        gw.Worker().determine_available_memory()
    except BaseException as e:
        out["call_error"] = "%s: %s" % (type(e).__name__, e)
print(json.dumps(out))
"""

# Crash child: wraps two/three levels and dies per Q4_CHILD_MODE. Used to prove
# deepest_stage attributes the real deepest frame after a signal or a silent
# disappearance.
CRASH_CHILD = r"""
import json, os, sys, time, signal
sys.path.insert(0, os.environ["Q4_REPO"])
from acceptance.g0g9 import instrument

trace_file = os.environ.get("Q4_TRACE_FILE") or os.path.join(
    os.environ["Q4_TRACE_DIR"], "stages-%d.jsonl" % os.getpid())
sink = instrument.JsonlSink(trace_file)
mode = os.environ["Q4_CHILD_MODE"]


def prefill():
    if mode == "deep_exception":
        raise RuntimeError("ple prefill exploded")


def inner():
    if mode == "deep_exception":
        w_prefill()
        return
    if mode == "nested_exception":
        raise RuntimeError("gdn prefill kernel failed")
    if mode == "sigkill":
        os.kill(os.getpid(), signal.SIGKILL)
    if mode == "sigsegv":
        os.kill(os.getpid(), signal.SIGSEGV)
    if mode == "die_during":
        sys.stdout.flush()
        os._exit(7)
    if mode == "hang":
        while True:
            time.sleep(0.2)


w_prefill = instrument.wrap(prefill, "PLE_PREFILL", sink)
w_inner = instrument.wrap(inner, "DUMMY_RUN", sink)
w_outer = instrument.wrap(lambda: w_inner(), "PROFILE_RUN", sink)
w_outer()
"""


def _write_standin(root: Path) -> Path:
    for rel, body in _STANDIN.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    return root


def _env(tmp_path: Path, *, disable_sitecustomize=False, standin=None,
         trace=None) -> dict:
    env = dict(os.environ)
    parts = [str(HOOKS)]
    if standin:
        parts.append(str(standin))
    parts.append(str(REPO))
    old = env.get("PYTHONPATH")
    if old:
        parts.append(old)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["Q4_REPO"] = str(REPO)
    trace = str(trace or tmp_path / "traces")
    os.makedirs(trace, exist_ok=True)
    env["Q4_TRACE_DIR"] = trace
    if disable_sitecustomize:
        env["Q4_DISABLE_SITECUSTOMIZE"] = "1"
    else:
        env.pop("Q4_DISABLE_SITECUSTOMIZE", None)
    env.pop("Q4_CALL_ONE", None)
    return env


def _run(argv, env, timeout=120):
    return subprocess.run([sys.executable] + argv, env=env,
                          capture_output=True, text=True, timeout=timeout)


def _payload(p) -> dict | None:
    for line in reversed(p.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    return None


def _trace_recs(trace_dir) -> list[dict]:
    recs = []
    for f in Path(trace_dir).glob("stages-*.jsonl"):
        for line in f.read_text().splitlines():
            if line.strip():
                recs.append(json.loads(line))
    return recs


def _run_crash(tmp_path: Path, mode: str, *, disable_fallback=False,
               trace_file=None, timeout=10):
    env = _env(tmp_path, disable_sitecustomize=disable_fallback)
    env["Q4_CHILD_MODE"] = mode
    if trace_file:
        env["Q4_TRACE_FILE"] = str(trace_file)
    script = tmp_path / "crash_child.py"
    script.write_text(CRASH_CHILD)
    p = subprocess.run([sys.executable, str(script)], env=env,
                        capture_output=True, text=True, timeout=timeout)
    return p, env


# ---------------------------------------------------------------------------
# Explicit bootstrap vs sitecustomize fallback
# ---------------------------------------------------------------------------

def test_explicit_bootstrap_markers_without_sitecustomize(tmp_path):
    """Explicit path must produce markers with the fallback switched off."""
    standin = _write_standin(tmp_path / "standin")
    env = _env(tmp_path, disable_sitecustomize=True, standin=standin)
    env["Q4_CALL_ONE"] = "1"
    child = tmp_path / "child_probe.py"
    child.write_text(CHILD_PROBE)

    p = _run(["-m", "bootstrap", "--entry", str(child)], env)
    payload = _payload(p)
    assert payload, p.stderr[-1200:]
    for name in ("Worker.determine_available_memory", "Worker.load_model",
                 "Worker.init_device", "GPUModelRunner.profile_run",
                 "GPUModelRunner._dummy_run"):
        assert payload[name] is True, name

    recs = _trace_recs(env["Q4_TRACE_DIR"])
    boots = [r for r in recs if r["stage"] == "__BOOTSTRAP__"]
    assert boots, "no bootstrap install record"
    assert all(r["source"] == "bootstrap" for r in boots)
    assert boots[0]["sources"] == ["bootstrap"]
    assert not any(r.get("source") == "sitecustomize" for r in recs)
    assert "gdn prefill kernel failed" in (payload.get("call_error") or "")


def test_both_routes_install_once_without_duplicate_records(tmp_path):
    """Fallback on top of explicit bootstrap: single wrap, no duplicate phase."""
    standin = _write_standin(tmp_path / "standin")
    env = _env(tmp_path, standin=standin)  # both enabled
    env["Q4_CALL_ONE"] = "1"
    child = tmp_path / "child_probe.py"
    child.write_text(CHILD_PROBE)

    p = _run(["-m", "bootstrap", "--entry", str(child)], env)
    payload = _payload(p)
    assert payload, p.stderr[-1200:]
    assert all(v is True for v in payload.values() if isinstance(v, bool))

    recs = _trace_recs(env["Q4_TRACE_DIR"])
    boots = [r for r in recs if r["stage"] == "__BOOTSTRAP__"]
    # The latest snapshot lists each installing source once: the finder was
    # not installed twice, even though the two routes both ran.
    last = boots[-1]
    assert sorted(last["sources"]) == ["bootstrap", "sitecustomize"]

    # One wrapped call yields one enter per stage, not two.
    enters = [r["stage"] for r in recs if r["phase"] == "enter"]
    for stage in ("PROFILE_RUN", "PROFILE_RUN_BODY", "DUMMY_RUN"):
        assert enters.count(stage) == 1, (stage, enters)


def test_fallback_inert_without_trace_dir(tmp_path):
    """No Q4_TRACE_DIR: nothing wrapped, no trace file written."""
    standin = _write_standin(tmp_path / "standin")
    env = _env(tmp_path, standin=standin)
    env.pop("Q4_TRACE_DIR")
    child = tmp_path / "child_probe.py"
    child.write_text(CHILD_PROBE)

    p = _run(["-m", "bootstrap", "--entry", str(child)], env)
    payload = _payload(p)
    assert payload, p.stderr[-1200:]
    assert not any(v for v in payload.values() if isinstance(v, bool))
    assert not list(Path(env["Q4_REPO"]).glob("stages-*.jsonl"))


# ---------------------------------------------------------------------------
# Six fault scenarios through deepest_stage
# ---------------------------------------------------------------------------

def test_scenario_nested_exception_propagation(tmp_path):
    """Inner frame is the origin; enclosing frames re-raise the same error."""
    from ..instrument import deepest_stage
    p, env = _run_crash(tmp_path, "nested_exception")
    assert p.returncode != 0
    got = deepest_stage(str(next(Path(env["Q4_TRACE_DIR"]).glob("stages-*.jsonl"))))
    assert got["failed"] == "DUMMY_RUN"
    assert got["stage"] == "DUMMY_RUN"
    assert got["exited"] is True
    assert "gdn prefill kernel failed" in (got["error"] or "")


def test_scenario_sigkill_leaves_unfinished_trace(tmp_path):
    """SIGKILL: entered stages, no fail/exit record -> exited is False."""
    from ..instrument import deepest_stage
    p, env = _run_crash(tmp_path, "sigkill")
    assert p.returncode == -9
    got = deepest_stage(str(next(Path(env["Q4_TRACE_DIR"]).glob("stages-*.jsonl"))))
    assert got["stage"] == "DUMMY_RUN"
    assert got["failed"] is None
    assert got["exited"] is False


def test_scenario_sigsegv_leaves_unfinished_trace(tmp_path):
    """SIGSEGV: same shape as SIGKILL - handler skipped, unfinished on disk."""
    from ..instrument import deepest_stage
    p, env = _run_crash(tmp_path, "sigsegv")
    assert p.returncode == -11
    got = deepest_stage(str(next(Path(env["Q4_TRACE_DIR"]).glob("stages-*.jsonl"))))
    assert got["stage"] == "DUMMY_RUN"
    assert got["failed"] is None
    assert got["exited"] is False


def test_scenario_silent_disappearance_after_timeout(tmp_path):
    """No normal exit event: a hung child killed by the supervisor, no exit."""
    from ..instrument import deepest_stage
    env = _env(tmp_path)
    env["Q4_CHILD_MODE"] = "hang"
    script = tmp_path / "crash_child.py"
    script.write_text(CRASH_CHILD)

    proc = subprocess.Popen([sys.executable, str(script)], env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           text=True, start_new_session=True)
    try:
        proc.wait(timeout=1.5)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, 9)
        proc.wait(timeout=10)

    got = deepest_stage(str(next(Path(env["Q4_TRACE_DIR"]).glob("stages-*.jsonl"))))
    assert got["stage"] == "DUMMY_RUN"
    assert got["failed"] is None
    assert got["exited"] is False


def test_scenario_die_during_is_unfinished(tmp_path):
    """os._exit mid-stage: no Python cleanup, trace stays unfinished."""
    from ..instrument import deepest_stage
    p, env = _run_crash(tmp_path, "die_during")
    assert p.returncode == 7
    got = deepest_stage(str(next(Path(env["Q4_TRACE_DIR"]).glob("stages-*.jsonl"))))
    assert got["stage"] == "DUMMY_RUN"
    assert got["failed"] is None
    assert got["exited"] is False


def test_scenario_multi_workers_resolve_independently(tmp_path):
    """Two real workers, separate traces: each resolves on its own pid."""
    from ..instrument import deepest_stage
    env_a = _env(tmp_path / "a")
    env_b = _env(tmp_path / "b")
    env_a["Q4_CHILD_MODE"] = "nested_exception"
    env_b["Q4_CHILD_MODE"] = "nested_exception"
    script = tmp_path / "crash_child.py"
    script.write_text(CRASH_CHILD)

    pa = subprocess.Popen([sys.executable, str(script)], env=env_a,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    pb = subprocess.Popen([sys.executable, str(script)], env=env_b,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    pa.wait(timeout=10)
    pb.wait(timeout=10)

    ga = deepest_stage(str(next(Path(env_a["Q4_TRACE_DIR"]).glob("stages-*.jsonl"))))
    gb = deepest_stage(str(next(Path(env_b["Q4_TRACE_DIR"]).glob("stages-*.jsonl"))))
    assert (ga["failed"], ga["stage"], ga["exited"]) == ("DUMMY_RUN", "DUMMY_RUN", True)
    assert (gb["failed"], gb["stage"], gb["exited"]) == ("DUMMY_RUN", "DUMMY_RUN", True)
    assert ga["pid"] != gb["pid"]


def test_scenario_concurrent_faults_pick_deeper_frame(tmp_path):
    """Shared file, two pids failing at different depths: deepest wins."""
    from ..instrument import deepest_stage
    shared = tmp_path / "shared.jsonl"
    env_a = _env(tmp_path / "a")
    env_b = _env(tmp_path / "b")
    env_a["Q4_CHILD_MODE"] = "nested_exception"   # fails at DUMMY_RUN (depth 2)
    env_b["Q4_CHILD_MODE"] = "deep_exception"    # fails at PLE_PREFILL (depth 3)
    env_a["Q4_TRACE_FILE"] = str(shared)
    env_b["Q4_TRACE_FILE"] = str(shared)
    script = tmp_path / "crash_child.py"
    script.write_text(CRASH_CHILD)

    pa = subprocess.Popen([sys.executable, str(script)], env=env_a,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    pb = subprocess.Popen([sys.executable, str(script)], env=env_b,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    pa.wait(timeout=10)
    pb.wait(timeout=10)

    got = deepest_stage(str(shared))
    assert got["failed"] == "PLE_PREFILL"
    assert got["stage"] == "PLE_PREFILL"
    assert got["exited"] is True
    # The owning pid must be the one that reached PLE_PREFILL.
    from ..instrument import records
    owner = [r for r in records(str(shared)) if r.get("pid") == got["pid"]]
    assert any(r["stage"] == "PLE_PREFILL" for r in owner)


# ---------------------------------------------------------------------------
# Entry parameter regression guards
# ---------------------------------------------------------------------------

def test_worker_probe_missing_required_arg_fails_readably(tmp_path):
    """Missing --rank: argparse must exit non-zero with a readable message."""
    out = tmp_path / "rank.json"
    p = _run([str(WORKER_PROBE), "--model", str(tmp_path / "m"),
              "--out", str(out)], _env(tmp_path), timeout=60)
    assert p.returncode != 0
    combined = (p.stderr or "") + (p.stdout or "")
    assert "--rank" in combined
    assert "required" in combined.lower()


def test_worker_probe_illegal_rank_value_fails_readably(tmp_path):
    """Non-integer --rank: argparse rejects it, no swallowed crash."""
    out = tmp_path / "rank.json"
    p = _run([str(WORKER_PROBE), "--rank", "abc", "--model",
              str(tmp_path / "m"), "--out", str(out)],
             _env(tmp_path), timeout=60)
    assert p.returncode != 0
    combined = (p.stderr or "") + (p.stdout or "")
    assert "invalid int" in combined.lower() or "invalid" in combined.lower()


def test_bootstrap_requires_entry(tmp_path):
    """Bootstrap without --entry: argparse error, non-zero, readable."""
    p = _run(["-m", "bootstrap"], _env(tmp_path))
    assert p.returncode != 0
    assert "--entry" in (p.stderr or "")


def test_bootstrap_bad_entry_fails_readably(tmp_path):
    """A nonexistent entry script must surface a clear failure, not vanish."""
    p = _run(["-m", "bootstrap", "--entry", "/no/such/worker.py"],
             _env(tmp_path))
    assert p.returncode != 0
    combined = (p.stderr or "") + (p.stdout or "")
    assert combined.strip(), "no error output at all"
    assert "No such file" in combined or "FileNotFoundError" in combined \
        or "run_path" in combined


def test_ensure_trace_dir_reports_unwritable(tmp_path):
    from ..stages.g8_model import ensure_trace_dir
    blocker = tmp_path / "afile"
    blocker.write_text("x")
    msg = ensure_trace_dir(blocker)
    assert msg and "not writable" in msg


def test_ensure_trace_dir_ok(tmp_path):
    from ..stages.g8_model import ensure_trace_dir
    msg = ensure_trace_dir(tmp_path / "traces")
    assert msg == ""


def test_bootstrap_argv_shape_is_stable():
    from ..stages.g8_model import bootstrap_argv
    argv = bootstrap_argv("py", "entry.py", ["--model", "m", "--tp", "2"])
    assert argv == ["py", "-m", "bootstrap", "--entry", "entry.py",
                    "--model", "m", "--tp", "2"]


def test_attribute_empty_traces_is_not_a_crash(tmp_path):
    from ..stages.g8_model import attribute
    got = attribute(str(tmp_path / "no-snapshot.json"), str(tmp_path / "no-dir"))
    assert got["probe_stage"] is None
    assert got["worker_stage"] is None
    assert got["traces"] == 0


def test_probe_env_layout_puts_hooks_first(tmp_path):
    from ..stages.g8_model import probe_env
    env = probe_env(SimpleNamespace(repo=REPO), tmp_path / "traces")
    parts = env["PYTHONPATH"].split(os.pathsep)
    assert parts[0] == str(HOOKS)
    assert str(REPO) in parts
    assert env["Q4_TRACE_DIR"] == str(tmp_path / "traces")
    assert env["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
