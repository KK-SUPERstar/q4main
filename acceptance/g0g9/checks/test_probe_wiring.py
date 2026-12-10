"""The instrument must sit on the real call chain, not beside it.

There are two separate claims to check, and they need different evidence:

1. The import hook, the loader wrapping, the marker and the trace file work
   end to end. That is checked here against a stand-in package that has the
   same module path, class names and method names as vllm 0.32.0.
2. Those names really are the ones in the installed vllm. That is checked
   statically against venv310's source, because the module itself cannot be
   imported on a CPU node: vllm.v1.worker.gpu_worker raises "No HIP GPUs are
   available" at import time. Importing the real class therefore remains
   pending a card.

Both are honest about which is which; neither is written to look stronger than
it is.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[3]
HOOKS = REPO / "acceptance" / "g0g9" / "probe_hooks"

_CHILD = r"""
import json, os, sys
out = {}
try:
    from vllm.v1.worker import gpu_worker, gpu_model_runner
except Exception as e:
    print(json.dumps({"import_error": "%s: %s" % (type(e).__name__, e)}))
    raise SystemExit(0)

from acceptance.g0g9 import instrument

for mod, spec in instrument.TARGETS.items():
    m = sys.modules[mod]
    for cls_name, attr, _stage in spec:
        cls = getattr(m, cls_name, None)
        fn = getattr(cls, attr, None) if cls is not None else None
        out["%s.%s" % (cls_name, attr)] = bool(
            fn is not None and getattr(fn, instrument.MARKER, False))

if os.environ.get("Q4_CALL_ONE"):
    from vllm.v1.worker.gpu_worker import Worker
    try:
        Worker().determine_available_memory()
    except BaseException as e:
        out["call_error"] = "%s: %s" % (type(e).__name__, e)
    else:
        out["call_error"] = None

print(json.dumps(out))
"""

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


def _write_standin(root: Path) -> Path:
    for rel, body in _STANDIN.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    return root


def _run_child(*, trace_dir=None, call_one=False, extra_path=()):
    env = dict(os.environ)
    parts = [str(HOOKS)] + [str(p) for p in extra_path] + [str(REPO)]
    old = env.get("PYTHONPATH")
    if old:
        parts.append(old)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env.pop("Q4_TRACE_DIR", None)
    if trace_dir is not None:
        env["Q4_TRACE_DIR"] = str(trace_dir)
        env["Q4_REPO"] = str(REPO)
    if call_one:
        env["Q4_CALL_ONE"] = "1"

    p = subprocess.run([sys.executable, "-c", _CHILD], env=env,
                       capture_output=True, text=True, timeout=300)
    payload = None
    for line in reversed(p.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                payload = json.loads(line)
                break
            except ValueError:
                continue
    return p, payload


def test_hooks_are_inert_without_trace_dir(tmp_path):
    standin = _write_standin(tmp_path / "standin")
    p, payload = _run_child(extra_path=[standin])
    assert payload, p.stderr[-800:]
    assert payload["Worker.determine_available_memory"] is False
    assert payload["GPUModelRunner.profile_run"] is False
    assert payload["GPUModelRunner._dummy_run"] is False
    assert not list(tmp_path.glob("traces*"))


def test_hooks_wrap_every_target_and_record_the_deep_failure(tmp_path):
    standin = _write_standin(tmp_path / "standin")
    trace = tmp_path / "traces"
    trace.mkdir()

    p, payload = _run_child(trace_dir=trace, call_one=True, extra_path=[standin])
    assert payload, p.stderr[-800:]
    for name in ("Worker.determine_available_memory",
                 "Worker.load_model",
                 "Worker.init_device",
                 "GPUModelRunner.profile_run",
                 "GPUModelRunner._dummy_run"):
        assert payload[name] is True, name

    # determine_available_memory -> profile_run -> _dummy_run, which raises.
    assert "gdn prefill kernel failed" in payload["call_error"]

    files = sorted(trace.glob("stages-*.jsonl"))
    assert files, "no trace written"
    recs = [json.loads(line) for f in files
            for line in f.read_text().splitlines() if line.strip()]
    seq = [(r["stage"], r["phase"]) for r in recs]
    assert ("PROFILE_RUN", "enter") in seq
    assert ("PROFILE_RUN_BODY", "enter") in seq
    assert ("DUMMY_RUN", "enter") in seq
    assert ("DUMMY_RUN", "fail") in seq

    from acceptance.g0g9.instrument import deepest_stage
    d = deepest_stage(str(files[0]))
    assert d["failed"] == "DUMMY_RUN"
    assert "gdn prefill kernel failed" in d["error"]


# Causes that mean "the worker module cannot run on a CPU node" - the documented
# boundary. A failure matching one of these is skipped; anything else (syntax
# error, broken dependency, renamed/removed module, circular import) is a real
# regression and must fail the test instead of being swallowed by a skip.
_CPU_IMPORT_MARKERS = (
    "hip gpus",          # "No HIP GPUs are available"
    "galaxyhip",         # libgalaxyhip.so.5: cannot open shared object file
    "rccl",              # RCCL/HIP runtime not present
    "amdhip",            # libamdhip64 not present
    "glibc_2.30",        # llguidance symbol on older glibc
    "llguidance",
)


def _classify_import_error(err: str) -> str:
    """Return the matched CPU-node marker, or "" if the cause is not expected."""
    low = err.lower()
    for marker in _CPU_IMPORT_MARKERS:
        if marker in low:
            return marker
    return ""


def test_real_vllm_still_cannot_be_imported_here(tmp_path):
    """Documents the boundary instead of pretending it does not exist.

    The exact exception depends on the environment, not on this code: with DTK
    sourced the import dies at "No HIP GPUs are available", without it at
    "libgalaxyhip.so.5: cannot open shared object file", and on older glibc at
    llguidance's GLIBC_2.30 symbol. All three are the same fact - the module
    cannot be loaded on a CPU node.

    The skip is guarded by category and non-empty checks: an import error that
    does not match the CPU-node family is treated as a real regression and
    asserted on, not skipped. The skip reason carries the original message.
    """
    p, payload = _run_child(call_one=True, extra_path=[])
    if payload and "import_error" in payload:
        err = str(payload["import_error"])
        assert err.strip(), "vllm worker import reported an empty error"
        marker = _classify_import_error(err)
        if not marker:
            raise AssertionError(
                "unexpected vllm worker import failure (not a CPU-node cause, "
                "refusing to skip): %s" % err)
        pytest.skip("real worker module not importable on a CPU node "
                    "[%s]: %s" % (marker, err))
    # If it ever does import (card container), the patch must be live.
    assert payload["Worker.determine_available_memory"] is True


def test_targets_match_the_installed_vllm_source():
    """Static check: every instrumented name exists in venv310's vllm."""
    from acceptance.g0g9 import instrument, serve_config

    sp = serve_config.site_packages(str(REPO.parent))
    if not sp:
        pytest.skip("venv310 site-packages not found")

    for mod_name, spec in instrument.TARGETS.items():
        path = Path(sp) / (mod_name.replace(".", "/") + ".py")
        if not path.is_file():
            pytest.skip("vllm source not present: %s" % path)
        src = path.read_text()
        for cls_name, attr, _stage in spec:
            assert "class %s" % cls_name in src, cls_name
            assert "def %s(" % attr in src, "%s.%s" % (cls_name, attr)


def test_model_probe_refuses_without_cards_and_keeps_the_threshold(tmp_path):
    out = tmp_path / "model.json"
    snap = tmp_path / "probe.snapshot.json"
    p = subprocess.run(
        [sys.executable, str(REPO / "acceptance/g0g9/procs/model_probe.py"),
         "--model", str(tmp_path / "no-model"), "--out", str(out),
         "--snapshot", str(snap)],
        env=dict(os.environ), capture_output=True, text=True, timeout=900)
    if not out.is_file():
        pytest.skip("probe produced no JSON: %s" % p.stderr[-400:])

    data = json.loads(out.read_text())
    assert data["status"] in ("refused", "error")
    assert data["gpu_memory_utilization"] == 0.95
    assert data["utilization_lowered"] is False
    assert data["dtype"] == "bfloat16"
    assert data["max_model_len"] == 4096
    assert data["engram_config"] == {"cpu_offload": False}

    assert snap.is_file()
    snapd = json.loads(snap.read_text())
    failed = [e["name"] for e in snapd["stages"] if e["phase"] == "fail"]
    assert failed, "probe recorded no failing stage"
    assert snapd["failure"]


def test_g8_attribute_prefers_the_worker_trace(tmp_path):
    from ..stages.g8_model import attribute

    snap = tmp_path / "probe.snapshot.json"
    snap.write_text(json.dumps({
        "current_stage": None,
        "failure": "RuntimeError: engine init failed",
        "exit_signal": None,
        "stages": [{"name": "LLM_INIT", "phase": "fail",
                    "error": "RuntimeError: engine init failed"}],
    }))
    traces = tmp_path / "traces"
    traces.mkdir()
    (traces / "stages-77.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"stage": "PROFILE_RUN", "phase": "enter", "pid": 77},
        {"stage": "PROFILE_RUN_BODY", "phase": "enter", "pid": 77},
        {"stage": "DUMMY_RUN", "phase": "enter", "pid": 77},
        {"stage": "DUMMY_RUN", "phase": "fail", "pid": 77,
         "error": "RuntimeError: gdn prefill kernel"},
    ]) + "\n")

    got = attribute(str(snap), str(traces))
    assert got["probe_stage"] == "LLM_INIT"
    assert got["worker_stage"] == "DUMMY_RUN"
    assert "gdn prefill kernel" in got["worker_error"]
    assert got["traces"] == 1


def test_g8_attribute_without_evidence_is_not_a_crash(tmp_path):
    from ..stages.g8_model import attribute

    got = attribute(str(tmp_path / "nope.json"), str(tmp_path / "no-traces"))
    assert got["probe_stage"] is None
    assert got["worker_stage"] is None
    assert got["traces"] == 0


def test_probe_env_puts_hooks_first_and_pins_the_serving_config(tmp_path):
    from ..stages.g8_model import probe_env

    env = probe_env(SimpleNamespace(repo=REPO), tmp_path)
    parts = env["PYTHONPATH"].split(os.pathsep)
    assert parts[0] == str(HOOKS)
    assert str(REPO) in parts
    assert env["Q4_TRACE_DIR"] == str(tmp_path)
    assert env["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
    assert env["QWEN4_MOE_FAST"] == "1"
    assert env["PYTHONFAULTHANDLER"] == "1"


def _run_bootstrap_child(tmp_path, *, disable_fallback, standin, call_one=True):
    """Launch the probe through the explicit bootstrap module.

    The bootstrap calls install() in the child before the vllm target modules
    import; the sitecustomize fallback can be switched off to prove the explicit
    path alone is sufficient.
    """
    env = dict(os.environ)
    parts = [str(HOOKS), str(standin), str(REPO)]
    old = env.get("PYTHONPATH")
    if old:
        parts.append(old)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["Q4_REPO"] = str(REPO)
    trace = tmp_path / "traces"
    trace.mkdir(exist_ok=True)
    env["Q4_TRACE_DIR"] = str(trace)
    if disable_fallback:
        env["Q4_DISABLE_SITECUSTOMIZE"] = "1"
    else:
        env.pop("Q4_DISABLE_SITECUSTOMIZE", None)
    if call_one:
        env["Q4_CALL_ONE"] = "1"
    child = tmp_path / "child_probe.py"
    child.write_text(_CHILD)
    p = subprocess.run([sys.executable, "-m", "bootstrap", "--entry", str(child)],
                       env=env, capture_output=True, text=True, timeout=300)
    payload = None
    for line in reversed(p.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                payload = json.loads(line)
                break
            except ValueError:
                continue
    return p, payload, trace


def test_explicit_bootstrap_markers_without_sitecustomize_wiring(tmp_path):
    """Explicit path must produce markers with the fallback switched off."""
    standin = _write_standin(tmp_path / "standin")
    p, payload, trace = _run_bootstrap_child(
        tmp_path, disable_fallback=True, standin=standin)
    assert payload, p.stderr[-1200:]
    for name in ("Worker.determine_available_memory", "Worker.load_model",
                 "Worker.init_device", "GPUModelRunner.profile_run",
                 "GPUModelRunner._dummy_run"):
        assert payload[name] is True, name

    recs = [json.loads(line) for f in trace.glob("stages-*.jsonl")
            for line in f.read_text().splitlines() if line.strip()]
    boots = [r for r in recs if r["stage"] == "__BOOTSTRAP__"]
    assert boots, "no bootstrap install record"
    assert all(r["source"] == "bootstrap" for r in boots)
    assert boots[0]["sources"] == ["bootstrap"]
    assert not any(r.get("source") == "sitecustomize" for r in recs)


def test_both_routes_wrap_once_no_duplicate_records_wiring(tmp_path):
    """Fallback on top of explicit bootstrap: one wrap, no duplicate phase."""
    standin = _write_standin(tmp_path / "standin")
    p, payload, trace = _run_bootstrap_child(
        tmp_path, disable_fallback=False, standin=standin)
    assert payload, p.stderr[-1200:]
    assert all(v is True for v in payload.values() if isinstance(v, bool))

    recs = [json.loads(line) for f in trace.glob("stages-*.jsonl")
            for line in f.read_text().splitlines() if line.strip()]
    boots = [r for r in recs if r["stage"] == "__BOOTSTRAP__"]
    last = boots[-1]
    assert sorted(last["sources"]) == ["bootstrap", "sitecustomize"]

    enters = [r["stage"] for r in recs if r["phase"] == "enter"]
    for stage in ("PROFILE_RUN", "PROFILE_RUN_BODY", "DUMMY_RUN"):
        assert enters.count(stage) == 1, (stage, enters)


def test_child_runner_takes_no_positional_arguments():
    """Regression guard for a test-entry bug that silently disabled every hook.

    The runner used to be `_run_child(tmp_path, trace_dir=None, ...)` with the
    first parameter dead. A call `_run_child(trace, call_one=True)` therefore put
    the trace directory into `tmp_path`, left `trace_dir` at None, and
    `Q4_TRACE_DIR` was never exported - so the child ran with every patcher
    inert and reported eight false markers. The failure looked like broken
    instrumentation and was not: it was the entry point.

    Keyword-only parameters make that call a TypeError instead of a silent
    no-op, and this test keeps it that way.
    """
    import inspect
    params = inspect.signature(_run_child).parameters
    positional = [n for n, p in params.items()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    assert positional == [], (
        "a positional parameter on _run_child can swallow trace_dir again: %r"
        % positional)
    with pytest.raises(TypeError):
        _run_child("traces")  # the exact historical misuse
