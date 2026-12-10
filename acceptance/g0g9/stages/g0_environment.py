"""G0 - toolchain, interpreter, artifacts, data completeness.

Runs on any node. This is the only stage that is meaningful before cards are
allocated, so it must be honest about what it can and cannot prove.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

from ..base import Context, Stage, StageResult


def _cap(argv, timeout=20):
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return (p.stdout or "") + (p.stderr or "")


class G0Environment(Stage):
    id = "G0"
    title = "toolchain, interpreter, artifacts, data"
    requires_gpu = False
    timeout_s = 240.0

    def run(self, ctx: Context) -> StageResult:
        import time
        t0 = time.time()
        ev = ctx.evidence_dir(self.id)
        metrics = {}
        problems = []

        dtk = Path(os.environ.get("Q4DTK", "/public/software/compiler/dtk-26.04"))
        (ev / "dtk_path.txt").write_text(str(dtk))
        if not (dtk / "env.sh").is_file():
            problems.append(f"DTK env.sh missing at {dtk}")
        hipcc = dtk / "bin" / "hipcc"
        ver = _cap([str(hipcc), "--version"]) if hipcc.is_file() else None
        if not ver:
            problems.append("hipcc not runnable")
        else:
            (ev / "hipcc_version.txt").write_text(ver)
            for line in ver.splitlines():
                if "dcc version" in line:
                    metrics["dcc"] = line.split(":", 1)[-1].strip()
                if "clang version" in line:
                    tail = line.split("version", 1)[-1]
                    m = re.search(r"\d+\.\d+\.\d+", tail)
                    metrics["clang"] = m.group(0) if m else tail.strip()[:40]

        cfg = dtk / "bin" / "hipconfig"
        hc = _cap([str(cfg), "--version"]) if cfg.is_file() else None
        if hc:
            (ev / "hipconfig.txt").write_text(hc)
            metrics["hipconfig_lines"] = len(hc.splitlines())

        from .. import hw_probe
        rccl = hw_probe.rccl_info(dtk)
        metrics["rccl_found"] = rccl.get("found")
        metrics["rccl_path"] = rccl.get("path")
        metrics["rccl_size_bytes"] = rccl.get("size_bytes")
        metrics["rccl_hsa_fine_grain_warning"] = rccl.get("fine_grain_warning_present")

        if not Path(ctx.py).is_file():
            problems.append(f"interpreter missing: {ctx.py}")
        else:
            metrics["python"] = _cap([ctx.py, "-V"], 15) or ""

        sp = Path(ctx.py).parent.parent / "lib" / "python3.10" / "site-packages"
        alt = ctx.repo / "venv310" / "lib" / "python3.10" / "site-packages"
        cands = []
        if os.environ.get("Q4SP"):
            cands.append(Path(os.environ["Q4SP"]))
        # the venv is where torch/vllm actually live, so it is preferred over
        # whatever the bare interpreter ships with
        cands.extend([alt, sp])
        site = next((c for c in cands if c.is_dir()), None)
        metrics["site_packages_candidates"] = [str(c) for c in cands]
        if site is None:
            problems.append(f"site-packages not found in any of {cands}")
        else:
            metrics["site_packages_entries"] = len(list(site.iterdir()))
            metrics["site_packages"] = str(site)
            has_torch = (site / "torch").is_dir()
            has_vllm = (site / "vllm").is_dir()
            metrics["site_packages_has_torch"] = has_torch
            metrics["site_packages_has_vllm"] = has_vllm
            if not (has_torch and has_vllm):
                problems.append(
                    f"{site} lacks torch/vllm (torch={has_torch}, vllm={has_vllm})")

        libs = sorted(ctx.ops_dir.glob("*.so")) if ctx.ops_dir.is_dir() else []
        metrics["op_libs"] = [p.name for p in libs]
        if len(libs) < 3:
            problems.append(f"expected 3 op libs in {ctx.ops_dir}, found {len(libs)}")

        model = ctx.model_dir
        cfgj = model / "config.json"
        if not cfgj.is_file():
            problems.append(f"model config.json missing in {model}")
        else:
            total = 0
            n = 0
            for root, _d, names in os.walk(model):
                for f in names:
                    try:
                        total += os.path.getsize(os.path.join(root, f))
                    except OSError:
                        pass
                    n += 1
            metrics["model_gib"] = round(total / 2**30, 2)
            metrics["model_files"] = n
            (ev / "model_inventory.txt").write_text(f"{n} files, {total} bytes")
            if total < 100 * 2**30:
                problems.append(f"model only {total/2**30:.2f} GiB, expected ~106")

        for name, val in metrics.items():
            (ev / f"{name}.txt").write_text(str(val))

        if problems:
            return self.fail(t0, "; ".join(problems), metrics, str(ev))
        return self.ok(t0, "toolchain and data complete", metrics, str(ev))
