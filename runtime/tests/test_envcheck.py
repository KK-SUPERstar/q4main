import os

import pytest

from q4runtime import envcheck
from q4runtime.envcheck import CheckResult, EnvSpec, check_port, check_model_dir, passed


def _spec(tmp_path, **kw):
    base = dict(
        python=os.sys.executable,
        site_packages=kw.pop("site_packages", str(tmp_path / "sp")),
        model_dir=kw.pop("model_dir", str(tmp_path / "model")),
        chat_template=kw.pop("chat_template", str(tmp_path / "tpl.jinja")),
        op_lib_dir=kw.pop("op_lib_dir", str(tmp_path / "ops")),
        port=kw.pop("port", 0),
    )
    base.update(kw)
    return EnvSpec(**base)


def test_missing_model_dir_is_fatal(tmp_path):
    r = check_model_dir(_spec(tmp_path))
    assert not r.ok and r.fatal and "missing" in r.detail


def test_dir_without_config_is_fatal(tmp_path):
    d = tmp_path / "model"
    d.mkdir()
    (d / "w.safetensors").write_bytes(b"x" * 16)
    r = check_model_dir(_spec(tmp_path))
    assert not r.ok and r.fatal and "config.json" in r.detail


def test_incomplete_copy_caught_by_size_floor(tmp_path):
    d = tmp_path / "model"
    d.mkdir()
    (d / "config.json").write_text("{}")
    (d / "w.safetensors").write_bytes(b"x" * 1024)
    spec = _spec(tmp_path, min_model_bytes=10 * 2**20)
    r = check_model_dir(spec)
    assert not r.ok and r.fatal and "copy incomplete" in r.detail


def test_complete_model_passes(tmp_path):
    d = tmp_path / "model"
    d.mkdir()
    (d / "config.json").write_text("{}")
    (d / "w.safetensors").write_bytes(b"x" * 2048)
    r = check_model_dir(_spec(tmp_path, min_model_bytes=1024))
    assert r.ok and "GiB" in r.detail


def test_port_conflict_detected(tmp_path):
    import socket
    s = socket.socket()
    s.bind(("0.0.0.0", 0))
    s.listen(1)
    port = s.getsockname()[1]
    try:
        r = check_port(_spec(tmp_path, port=port))
        assert not r.ok and r.fatal and "busy" in r.detail
    finally:
        s.close()


def test_gate_blocks_on_any_fatal(tmp_path):
    rows = [
        CheckResult("a", True, True, "ok"),
        CheckResult("b", False, True, "bad"),
        CheckResult("c", False, False, "warn only"),
    ]
    assert not passed(rows)
    blocked = envcheck.format_report(rows)
    assert blocked.startswith("ENV GATE: BLOCKED")
    assert "[FAIL] b" in blocked and "[WARN] c" in blocked


def test_non_fatal_warning_does_not_block(tmp_path):
    rows = [
        CheckResult("a", True, True, "ok"),
        CheckResult("c", False, False, "warn only"),
    ]
    assert passed(rows)
