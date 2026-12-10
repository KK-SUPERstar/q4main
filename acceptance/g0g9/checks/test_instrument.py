"""Stage tracing: the record must name the function that broke."""
from __future__ import annotations

import json
import os

import pytest

from .. import instrument


def _lines(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def test_wrap_records_enter_and_exit(tmp_path):
    sink = instrument.JsonlSink(str(tmp_path / "t.jsonl"))

    def body(x):
        return x * 2

    wrapped = instrument.wrap(body, "DUMMY_RUN", sink)
    assert wrapped(3) == 6
    lines = _lines(sink.path)
    assert [l["phase"] for l in lines] == ["enter", "exit"]
    assert lines[0]["stage"] == "DUMMY_RUN"
    assert lines[1]["dur_s"] >= 0.0


def test_wrap_records_failure_with_traceback(tmp_path):
    sink = instrument.JsonlSink(str(tmp_path / "t.jsonl"))

    def boom():
        raise ValueError("ple table unallocated")

    wrapped = instrument.wrap(boom, "PROFILE_RUN", sink)
    with pytest.raises(ValueError):
        wrapped()
    lines = _lines(sink.path)
    assert lines[-1]["phase"] == "fail"
    assert "ValueError: ple table unallocated" == lines[-1]["error"]
    assert "boom" in lines[-1]["traceback"]


def test_wrap_is_idempotent():
    sink = instrument.JsonlSink(os.devnull)

    def body():
        return 1

    once = instrument.wrap(body, "X", sink)
    twice = instrument.wrap(once, "X", sink)
    assert once is twice


def test_install_patches_and_reports_what_it_did(tmp_path):
    sink = instrument.JsonlSink(str(tmp_path / "t.jsonl"))

    class Worker:
        def determine_available_memory(self):
            return 42

    assert instrument.install(Worker, "determine_available_memory",
                              "PROFILE_RUN", sink)
    assert Worker().determine_available_memory() == 42
    assert _lines(sink.path)[0]["stage"] == "PROFILE_RUN"

    # Missing attribute and already-patched attribute are both no-ops.
    assert not instrument.install(Worker, "no_such_attr", "X", sink)
    assert not instrument.install(Worker, "determine_available_memory", "X", sink)


def test_deepest_stage_reports_nested_failure(tmp_path):
    path = tmp_path / "t.jsonl"
    recs = [
        {"stage": "PROFILE_RUN", "phase": "enter", "pid": 1},
        {"stage": "PROFILE_RUN_BODY", "phase": "enter", "pid": 1},
        {"stage": "DUMMY_RUN", "phase": "enter", "pid": 1},
        {"stage": "DUMMY_RUN", "phase": "fail", "pid": 1, "dur_s": 3.2,
         "error": "RuntimeError: gdn kernel"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    d = instrument.deepest_stage(str(path))
    assert d["stage"] == "DUMMY_RUN"
    assert d["failed"] == "DUMMY_RUN"
    assert "gdn kernel" in d["error"]


def test_deepest_stage_tolerates_missing_and_torn_files(tmp_path):
    assert instrument.deepest_stage(str(tmp_path / "nope.jsonl"))["stage"] is None

    torn = tmp_path / "torn.jsonl"
    torn.write_text('{"stage": "DUMMY_RUN", "phase": "enter", "pid": 2}\n{"stage": "DU')
    d = instrument.deepest_stage(str(torn))
    assert d["stage"] == "DUMMY_RUN"


def test_sink_never_raises_when_it_cannot_write(tmp_path):
    sink = instrument.JsonlSink(str(tmp_path / "t.jsonl"))
    sink.path = str(tmp_path / "missing-dir" / "x.jsonl")
    sink.write({"stage": "X"})
    assert sink.errors == 1


def test_stage_context_records_fail_then_reraises(tmp_path):
    from ..crash_guard import CrashGuard

    guard = CrashGuard(str(tmp_path / "s.json"))
    with pytest.raises(RuntimeError):
        with instrument.stage(guard, "LAYER_FORWARD"):
            raise RuntimeError("qsa requires bf16")
    assert guard.failed_stage() == "LAYER_FORWARD"
    assert "qsa requires bf16" in (guard.failure or "")


def test_stage_context_records_exit_on_success(tmp_path):
    from ..crash_guard import CrashGuard

    guard = CrashGuard(str(tmp_path / "s.json"))
    with instrument.stage(guard, "PREFLIGHT"):
        pass
    assert guard.failed_stage() is None
    assert "PREFLIGHT" in guard.summary()["completed_stages"]
