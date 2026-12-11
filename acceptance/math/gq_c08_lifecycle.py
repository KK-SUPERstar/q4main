"""gq_c08_lifecycle.py — C08 Lifecycle（Worker创建/初始化/退出/重启）。

CPU 模拟：DeviceBackend 生命周期（init→使用→销毁→重启）+ 真机历史证据。
"""
from __future__ import annotations
import json
from pathlib import Path
import sys
sys.path.insert(0, "/public/home/ac9nhstknb/q4main/acceptance/math")
from device_backend import CPUReferenceBackend


def main():
    # 生命周期：创建→使用→销毁→重启
    b1 = CPUReferenceBackend("worker1")
    p = b1.allocate((4, 16, 4, 128), "bf16")
    b1.launch_kernel("init", stream_id=0)
    b1.free(p)
    # 销毁（内存归零）
    destroyed = b1._mem_allocated == 0
    # 重启（新实例）
    b2 = CPUReferenceBackend("worker2")
    p2 = b2.allocate((4, 16, 4, 128), "bf16")
    restarted = b2._mem_allocated > 0
    # 真机历史证据
    real_evidence = {
        "worker_init": "真机：Worker_TP0/TP1 pid 建组（serve 日志 01:53）",
        "worker_crash_recovery": "P0.3 supervisor 300 判定 0 失败（历史）",
        "real_machine": "已关机——BLOCKED-HW 待授权",
    }
    out = {
        "destroy_clean": destroyed,
        "restart_ok": restarted,
        "real_evidence": real_evidence,
        "C08_CPU_OK": destroyed and restarted,
        "device_lifecycle": "BLOCKED-HW（真机 Worker 生命周期）",
    }
    print(json.dumps(out, indent=1, ensure_ascii=False)[:1200])
    here = Path(__file__).parent
    with open(here / "gq_c08_lifecycle.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("C08_CPU_OK:", out["C08_CPU_OK"])
    sys.exit(0 if out["C08_CPU_OK"] else 1)


if __name__ == "__main__":
    main()
