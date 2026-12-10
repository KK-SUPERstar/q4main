"""The whole point: a failure names its stage and its worker."""
from __future__ import annotations

import json
import os
import sys

import pytest

from ..fakes import fake_enginecore

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(os.path.dirname(HERE), "fakes", "fake_worker.py")


def run(scenario, tmp_path):
    return fake_enginecore.run_scenario(scenario, str(tmp_path), WORKER)


def test_normal_all_clean(tmp_path):
    r = run("normal", tmp_path)
    assert r["failed_workers"] == []
    assert r["culprit"] is None
    assert r["leaked_after_cleanup"] == []
    assert all(w["exit_kind"] == "exited" for w in r["workers"].values())


def test_one_fails_names_the_stage(tmp_path):
    r = run("one_fails", tmp_path)
    assert r["failed_workers"] == ["worker1"]
    assert r["culprit"]["worker"] == "worker1"
    assert r["culprit"]["stage"] == "PROFILE_RUN"
    assert "RuntimeError" in (r["culprit"]["error"] or "")
    assert "PROFILE_RUN" in r["verdict"]
    # The worker that was healthy must not be blamed. It either finished on its
    # own or was cancelled by the engine; being cancelled is not a fault, so the
    # assertion is about attribution, not about how it happened to exit.
    w0 = r["workers"]["worker0"]
    assert w0["exit_kind"] == "exited" or "worker0" in r["cancelled"]
    assert "worker0" not in r["failed_workers"]


def test_cancel_all_after_first_failure(tmp_path):
    r = run("cancel_all", tmp_path)
    assert "worker1" in r["failed_workers"]
    assert "worker0" in r["cancelled"]
    assert r["leaked_after_cleanup"] == []


def test_timeout_names_profile_run(tmp_path):
    r = run("timeout", tmp_path)
    assert r["workers"]["worker0"]["exit_kind"] == "timeout"
    assert r["workers"]["worker0"]["terminated_by"] == "supervisor:timeout"
    assert r["worker_stages"]["worker0"]["stage"] == "PROFILE_RUN"


def test_sudden_exit_reports_last_stage(tmp_path):
    r = run("sudden_exit", tmp_path)
    assert r["workers"]["worker0"]["returncode"] == 7
    assert r["worker_stages"]["worker0"]["stage"] == "MODEL_LOAD"


def test_segv_is_signal_not_cleanup(tmp_path):
    r = run("segv", tmp_path)
    w = r["workers"]["worker0"]
    assert w["signal_no"] == 11
    assert w["terminated_by"] == "child"


def test_no_leaks_in_any_scenario(tmp_path):
    for scenario in ("normal", "one_fails", "timeout", "sudden_exit"):
        r = run(scenario, tmp_path / scenario)
        assert r["leaked_after_cleanup"] == [], scenario


def test_verdict_is_not_generic(tmp_path):
    """The old behaviour collapsed everything into one sentence."""
    r = run("one_fails", tmp_path)
    assert "Engine core initialization failed" not in r["verdict"]
    assert "worker1" in r["verdict"] and "PROFILE_RUN" in r["verdict"]
