"""gq_c01_device.py — C01 设备识别与环境证据（CPU 可核验部分）。

CPU 可核验：DTK 26.04 + hipcc 存在（编译目标 gfx936）；
真机历史证据绑定（hy-smi 双 HCU——真机关机前实测记录）。
设备执行 = BLOCKED-HW。
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path


def main():
    import sys
    # CPU 可核验：DTK 工具链
    dtk = Path("/public/software/compiler/dtk-26.04")
    hipcc = shutil.which("hipcc") or (str(dtk / "hip/bin/hipcc")
                                      if (dtk / "hip/bin/hipcc").exists()
                                      else None)
    # 历史真机证据（本 session 实测记录）
    real_hw_evidence = {
        "machine": "[REDACTED_INSTANCE] ([REDACTED_HOST]:[REDACTED_PORT])",
        "smi": "hy-smi：2x HCU（TP2 环境）",
        "dtk_bind": "sha256 判据（作业 1398530 历史）",
        "status": "真机已关机（2026-12-12 02:10）——BLOCKED-HW 待授权重启",
    }
    out = {
        "dtk_2604": dtk.exists(),
        "hipcc": bool(hipcc),
        "target_arch": "gfx936 (--offload-arch=gfx936)",
        "real_hw_evidence": real_hw_evidence,
        "device_execution": "BLOCKED-HW（真机授权后）",
        "C01_CPU_PARTIAL_OK": dtk.exists() and bool(hipcc),
    }
    print(json.dumps(out, indent=1, ensure_ascii=False)[:1200])
    here = Path(__file__).parent
    with open(here / "gq_c01_device.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("C01_CPU_OK:", out["C01_CPU_PARTIAL_OK"])
    sys.exit(0 if out["C01_CPU_PARTIAL_OK"] else 1)


if __name__ == "__main__":
    main()
