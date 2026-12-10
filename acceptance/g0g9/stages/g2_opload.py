"""G2 - dynamic load of the three native operator libraries.

dlopen is not proof of function, but it is proof that the libs link against the
runtime actually installed here, and q4_probe() reports the arch the compiled
code sees - which is the fact a directory name cannot give us.
"""
from __future__ import annotations

import ctypes
import json

from ..base import Context, Stage, StageResult

SYMBOLS = {
    "libq4gemv.so": ["q4_gemv_f16", "q4_gemv_pick", "q4_probe"],
    "libq4moe.so": ["q4_moe_fused", "q4_moe_pick"],
    "libq4gdn.so": ["q4_gdn_decode", "q4_gdn_conv1d"],
}


class G2OpLoad(Stage):
    id = "G2"
    title = "dlopen three operator libraries and resolve symbols"
    requires_gpu = True
    timeout_s = 180.0

    def run(self, ctx: Context) -> StageResult:
        import time
        t0 = time.time()
        ev = ctx.evidence_dir(self.id)
        report = {}
        problems = []

        for name, syms in SYMBOLS.items():
            path = ctx.ops_dir / name
            if not path.is_file():
                problems.append(f"{name} missing")
                report[name] = {"loaded": False, "error": "file missing"}
                continue
            try:
                lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
            except OSError as e:
                problems.append(f"{name} dlopen failed: {e}")
                report[name] = {"loaded": False, "error": str(e)}
                continue
            entry = {"loaded": True, "symbols": {}}
            for s in syms:
                try:
                    getattr(lib, s)
                    entry["symbols"][s] = True
                except AttributeError:
                    entry["symbols"][s] = False
                    problems.append(f"{name}:{s} unresolved")
            if hasattr(lib, "q4_probe"):
                lib.q4_probe.restype = ctypes.c_char_p
                probe = lib.q4_probe()
                entry["probe"] = probe.decode(errors="replace") if probe else None
            report[name] = entry

        probe_text = (report.get("libq4gemv.so") or {}).get("probe") or ""
        if probe_text:
            try:
                arch = json.loads(probe_text).get("arch", "")
            except json.JSONDecodeError:
                arch = probe_text
            report["probe_arch"] = arch
            if "gfx936" not in arch:
                problems.append(f"operator probe reports {arch}, not gfx936")

        (ev / "dlopen.json").write_text(json.dumps(report, indent=2))

        if problems:
            return self.fail(t0, "; ".join(problems), report, str(ev))
        return self.ok(t0, "3 libs loaded, all symbols resolved",
                       {"probe": probe_text, "libs": list(SYMBOLS)}, str(ev))
