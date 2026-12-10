import json
import socket
import sys
import time
from pathlib import Path

import pytest

from q4runtime.controller import Controller
from q4runtime.envcheck import EnvSpec
from q4runtime.state import Phase

FAKE_WORKER = r'''
import http.server, sys
port = int(sys.argv[1])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
'''

DEAD_WORKER = "import sys; sys.exit(3)"


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _spec(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "w.safetensors").write_bytes(b"x" * 4096)
    tpl = tmp_path / "tpl.jinja"
    tpl.write_text("{{ x }}")
    ops = tmp_path / "ops"
    ops.mkdir()
    for n in ("libq4gemv.so", "libq4moe.so", "libq4gdn.so"):
        (ops / n).write_bytes(b"ELF gfx936 payload")
    sp = tmp_path / "sp"
    sp.mkdir()
    return EnvSpec(
        python=sys.executable,
        site_packages=str(sp),
        model_dir=str(model),
        chat_template=str(tpl),
        op_lib_dir=str(ops),
        port=0,
        require_pkgs=(),
        min_model_bytes=1024,
    )


def _ctl(tmp_path):
    port = _free_port()
    return Controller(
        spec=_spec(tmp_path),
        health_url=f"http://127.0.0.1:{port}/health",
        evidence_dir=str(tmp_path / "ev"),
        expected_arch="gfx936",
    ), port


def test_full_lifecycle_with_fake_worker(tmp_path):
    ctl, port = _ctl(tmp_path)
    assert ctl.preflight(skip_hw=True)
    ok = ctl.start([sys.executable, "-c", FAKE_WORKER, str(port)],
                   log_path=str(tmp_path / "w.log"), ready_timeout=15.0)
    assert ok, ctl.report()
    assert ctl.sm.phase is Phase.SERVING
    assert ctl.stop()
    assert ctl.sm.phase is Phase.STOPPED
    trail = ctl.sm.trail()
    for p in ("env_check", "hw_check", "starting", "worker_init",
              "ready", "serving", "stopping", "stopped"):
        assert p in trail, trail


def test_dead_child_detected_fast(tmp_path):
    ctl, port = _ctl(tmp_path)
    assert ctl.preflight(skip_hw=True)
    t0 = time.time()
    ok = ctl.start([sys.executable, "-c", DEAD_WORKER],
                   log_path=str(tmp_path / "dead.log"), ready_timeout=30.0)
    elapsed = time.time() - t0
    assert not ok
    assert ctl.sm.phase is Phase.FAILED
    # must not sit on the 30s budget when the process is already gone
    assert elapsed < 10.0, elapsed
    assert "child exited rc=3" in ctl.sm.history[-1].reason


def test_health_timeout_produces_evidence(tmp_path):
    ctl, _port = _ctl(tmp_path)
    assert ctl.preflight(skip_hw=True)
    ok = ctl.start([sys.executable, "-c", "import time; time.sleep(30)"],
                   log_path=str(tmp_path / "hang.log"), ready_timeout=1.5)
    assert not ok
    assert ctl.sm.phase is Phase.FAILED
    ev = ctl.last_evidence
    assert ev and Path(ev).is_dir()
    manifest = json.loads((Path(ev) / "manifest.json").read_text())
    assert manifest["reason"].startswith("health not ready")
    assert manifest["extra"]["failed_phase"] == "worker_init"
    assert "env_check" in manifest["phase_trail"]


def test_env_gate_blocks_before_spawn(tmp_path):
    spec = _spec(tmp_path)
    spec.model_dir = str(tmp_path / "nope")
    ctl = Controller(spec=spec, evidence_dir=str(tmp_path / "ev"))
    assert not ctl.preflight(skip_hw=True)
    assert ctl.sm.phase is Phase.FAILED
    assert not ctl.sup.children


def test_hw_gate_blocks_on_wrong_arch(tmp_path, monkeypatch):
    from q4runtime import hwcheck
    monkeypatch.setattr(hwcheck, "probe", lambda: hwcheck.DeviceInfo(
        arch="gfx928", count=2, vram_bytes=0, source="fake"))
    ctl, _p = _ctl(tmp_path)
    assert not ctl.preflight(skip_hw=False)
    assert ctl.sm.phase is Phase.FAILED
    assert "arch mismatch" in ctl.sm.history[-1].reason
