"""G1 - real device identity.

Architecture is never taken from a directory name or an env var. At least two
independent sources must agree, and the operator library's own probe is one of
them because it reports what the compiled code actually runs on.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from ..base import Context, Stage, StageResult
from .. import hw_probe


class G1Hardware(Stage):
    id = "G1"
    title = "dual-card identity: arch, CU, VRAM, HIP/HSA, DTK, RCCL"
    requires_gpu = True
    timeout_s = 180.0

    def run(self, ctx: Context) -> StageResult:
        import time
        t0 = time.time()
        ev = ctx.evidence_dir(self.id)

        sources = hw_probe.arch_sources()
        (ev / "arch_sources.json").write_text(
            json.dumps(sources, indent=2, ensure_ascii=False))

        agreed = hw_probe.consensus_arch(sources, min_sources=2)
        if not agreed:
            return self.fail(
                t0,
                f"no arch consensus from >=2 sources: {json.dumps(sources)}",
                {"sources": sources},
                str(ev),
            )

        if agreed != "gfx936":
            return self.fail(
                t0,
                f"device is {agreed}, target is gfx936 - refusing to continue",
                {"sources": sources, "arch": agreed},
                str(ev),
            )

        devs = hw_probe.torch_devices()
        (ev / "torch_devices.json").write_text(json.dumps(devs, indent=2))
        if len(devs) < 2:
            return self.fail(
                t0, f"only {len(devs)} device(s) visible, TP2 needs 2",
                {"arch": agreed, "devices": devs}, str(ev))

        vrams = [d.get("vram_gib", 0) for d in devs[:2]]
        cus = [d.get("cu", 0) for d in devs[:2]]
        if min(vrams) <= 0:
            return self.fail(t0, f"VRAM unreadable: {vrams}",
                             {"devices": devs}, str(ev))
        # two cards for TP2 must be the same model
        if devs[0].get("name") != devs[1].get("name"):
            return self.fail(
                t0, f"mixed cards: {devs[0].get('name')} vs {devs[1].get('name')}",
                {"devices": devs}, str(ev))

        dtk = Path(os.environ.get("Q4DTK", "/public/software/compiler/dtk-26.04"))
        info = {
            "arch": agreed,
            "sources": sources,
            "devices": devs,
            "card_count": len(devs),
            "vram_gib_per_card": vrams,
            "cu": cus,
            "dtk": str(dtk),
            "rccl": hw_probe.rccl_info(dtk),
            "hip_runtime": hw_probe.hip_version(),
            "hsa": hw_probe.hsa_version(),
        }
        (ev / "hardware.json").write_text(
            json.dumps(info, indent=2, ensure_ascii=False))
        return self.ok(
            t0,
            f"{agreed} x{len(devs)}, {vrams[0]:.1f} GiB/card, {cus[0]} CU",
            info, str(ev),
        )
