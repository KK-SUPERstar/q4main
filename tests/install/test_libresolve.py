"""自研库解析顺序：ENV → INSTALLED → REPO → CWD，且来源可取证（禁止静默回退）。"""
from __future__ import annotations

import importlib.util
import os

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MOD = os.path.join(REPO, "production_overlay/vllm/models/qwen4_exp/amd/ops/_libresolve.py")


def load():
    spec = importlib.util.spec_from_file_location("libresolve_under_test", MOD)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_order_env_installed_repo(monkeypatch):
    m = load()
    monkeypatch.setenv("Q4_X_LIB", "/custom/libq4x.so")
    got = list(m.candidates("libq4x.so", "Q4_X_LIB"))
    assert [s for s, _ in got][:3] == ["ENV", "INSTALLED", "REPO"]
    assert got[0][1] == "/custom/libq4x.so"
    assert got[1][1].endswith(os.path.join("amd", "lib", "libq4x.so"))


def test_installed_before_repo_without_env(monkeypatch):
    m = load()
    monkeypatch.delenv("Q4_X_LIB", raising=False)
    got = list(m.candidates("libq4x.so", "Q4_X_LIB"))
    assert got[0][0] == "INSTALLED"
    assert got[1][0] == "REPO"


def test_note_records_source_and_failures():
    m = load()
    m.reset()
    m.note("libq4moe_bf16.so", "INSTALLED", "/x/libq4moe_bf16.so")
    m.note_fail("libq4hc_gemv.so", "no_candidate_loadable")
    st = m.native_lib_resolution()
    assert st["resolved"]["libq4moe_bf16.so"]["source"] == "INSTALLED"
    assert st["failures"]["libq4hc_gemv.so"] == "no_candidate_loadable"
