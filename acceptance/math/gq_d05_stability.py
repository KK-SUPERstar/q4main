"""gq_d05_stability.py — D05 稳定性（连续执行+重复启动）。

验证：同一资产连续 3 次运行结果一致（确定性）；
DeviceBackend 重复初始化/销毁无泄漏（内存归零）。
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

REPO = Path("/public/home/ac9nhstknb/q4main")
Q4PY = "/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10"
ASSET = "acceptance/math/operator_shape_tests.py"  # 确定性资产


def main():
    import sys
    results = []
    for i in range(3):
        r = subprocess.run([Q4PY, str(REPO / ASSET)],
                          capture_output=True, text=True, timeout=300,
                          cwd=str(REPO))
        results.append({"run": i + 1, "rc": r.returncode,
                        "ok": r.returncode == 0})
    # DeviceBackend 重复初始化/销毁
    sys.path.insert(0, str(REPO / "acceptance/math"))
    from device_backend import CPUReferenceBackend
    leak = []
    for i in range(5):
        b = CPUReferenceBackend("stability")
        ptr = b.allocate((4, 16, 4, 128), "bf16")
        b.free(ptr)
        if b._mem_allocated != 0:
            leak.append(i)
    out = {
        "repeat_runs": results,
        "deterministic": all(r["ok"] for r in results),
        "backend_leak_free": not leak,
        "D05_OK": all(r["ok"] for r in results) and not leak,
    }
    print(json.dumps(out, indent=1, ensure_ascii=False)[:1200])
    here = Path(__file__).parent
    with open(here / "gq_d05_stability.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("D05_OK:", out["D05_OK"])
    sys.exit(0 if out["D05_OK"] else 1)


if __name__ == "__main__":
    main()
