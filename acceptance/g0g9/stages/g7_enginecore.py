"""G7 - EngineCore and IPC readiness.

Reports two things separately rather than merging them into one green tick:
a real ZeroMQ round trip (hard requirement) and which EngineCore entry points
this vLLM ships (capability inventory). Building a core without a real
VllmConfig would prove only that a constructor tolerates garbage, so that is
left to G8/G9 where a real engine actually starts.
"""
from __future__ import annotations

import json
import subprocess
import time

from ..base import Context, Stage, StageResult


class G7EngineCore(Stage):
    id = "G7"
    title = "EngineCore entry points and IPC transport"
    requires_gpu = False
    timeout_s = 180.0

    def run(self, ctx: Context) -> StageResult:
        t0 = time.time()
        ev = ctx.evidence_dir(self.id)
        script = ctx.repo / "acceptance" / "g0g9" / "procs" / "enginecore_probe.py"
        out = ev / "probe.json"
        if not script.is_file():
            return self.fail(t0, f"probe script missing: {script}", {}, str(ev))

        try:
            p = subprocess.run(
                [ctx.py, str(script), "--out", str(out)],
                capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            return self.error(t0, "enginecore probe timed out", str(ev))
        (ev / "probe.log").write_text((p.stdout or "") + (p.stderr or ""))

        if not out.is_file():
            return self.fail(t0, f"probe produced no JSON (rc={p.returncode})",
                             {"rc": p.returncode}, str(ev))
        data = json.loads(out.read_text())

        ipc = data.get("ipc") or {}
        if not ipc.get("roundtrip_ok"):
            return self.fail(t0, f"zmq IPC round trip failed: {ipc}",
                             data, str(ev))

        ec = data.get("engine_core") or {}
        imports = {k: (v or {}).get("import") for k, v in ec.items()}
        if not any(imports.values()):
            return self.fail(
                t0, f"no EngineCore module importable: {imports}", data, str(ev))

        # record which capability is actually present, without claiming more
        present = {}
        for mod, info in ec.items():
            for name, sig in (info.get("present") or {}).items():
                if sig:
                    present[f"{mod}.{name}"] = sig
        absent = [k for k, v in imports.items() if not v]
        (ev / "enginecore.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False))

        # A module being absent is a version difference, not a fault, but it
        # must be stated rather than left for the reader to notice.
        note = f"zmq {ipc.get('zmq_version')} round trip ok"
        if absent:
            note += (f"; {', '.join(absent)} absent in this vLLM, "
                     f"engine launches via {', '.join(k for k, v in imports.items() if v)}")
        return self.ok(
            t0,
            f"{note}; {len(present)} entry points",
            {"ipc": ipc, "imports": imports, "entry_points": present,
             "absent_modules": absent},
            str(ev))
