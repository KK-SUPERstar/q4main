"""G8 - full model load at TP2 plus one decoder layer forward.

Loading 105 GiB is the expensive step, so it runs in its own process with a
generous deadline and its output is captured before any verdict is formed. A
failure here must leave enough behind to explain itself: the probe writes the
paths it tried and the full traceback.
"""
from __future__ import annotations

import json
import subprocess
import time

from ..base import Context, Stage, StageResult

LOAD_TIMEOUT = 2400.0


class G8Model(Stage):
    id = "G8"
    title = "TP2 model load and single decoder layer forward"
    requires_gpu = True
    timeout_s = 2600.0

    def run(self, ctx: Context) -> StageResult:
        t0 = time.time()
        ev = ctx.evidence_dir(self.id)
        script = ctx.repo / "acceptance" / "g0g9" / "procs" / "model_probe.py"
        out = ev / "model.json"
        log = ev / "model.log"
        if not script.is_file():
            return self.fail(t0, f"probe script missing: {script}", {}, str(ev))

        cmd = [ctx.py, str(script),
               "--model", str(ctx.model_dir),
               "--tp", "2",
               "--out", str(out)]
        (ev / "cmd.txt").write_text(" ".join(cmd))
        try:
            with open(log, "w") as lf:
                p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                   timeout=LOAD_TIMEOUT)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            return self.error(
                t0, f"model load exceeded {LOAD_TIMEOUT:.0f}s; log kept at {log}",
                str(ev))

        if not out.is_file():
            tail = ""
            try:
                tail = log.read_text()[-2000:]
            except OSError:
                pass
            return self.fail(t0, f"probe produced no JSON (rc={rc}); tail: {tail}",
                             {"rc": rc}, str(ev))

        data = json.loads(out.read_text())
        (ev / "model_summary.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False))

        if data.get("status") != "ok":
            return self.fail(
                t0,
                f"status={data.get('status')} "
                f"{data.get('error', '')} "
                f"mode={data.get('layer_mode')}",
                data, str(ev))

        if not data.get("layer_finite"):
            return self.fail(t0, "layer output contains non-finite values",
                             data, str(ev))

        return self.ok(
            t0,
            f"loaded {data.get('num_layers')} layers in {data.get('load_s')}s, "
            f"layer0 forward via '{data.get('layer_mode')}' "
            f"{data.get('layer_ms')}ms, finite",
            data, str(ev))
