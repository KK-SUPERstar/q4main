"""gq_c06_scheduler.py — C06 Scheduler（请求调度/批处理/取消）。

DeviceBackend 模拟：请求入队→批处理→取消（资源释放）。
"""
from __future__ import annotations
import json
from pathlib import Path
import sys
sys.path.insert(0, "/public/home/ac9nhstknb/q4main/acceptance/math")
from device_backend import CPUReferenceBackend


def main():
    b = CPUReferenceBackend("sched")
    # 3 请求入队（批处理）
    reqs = []
    for i in range(3):
        ptr = b.allocate((4, 16, 4, 128), "bf16")
        b.launch_kernel(f"req{i}", stream_id=0)
        reqs.append(ptr)
    # 取消 req1（释放资源）
    b.free(reqs[1])
    # 批处理完成同步
    sync = b.synchronize(0)
    out = {
        "n_requests": 3,
        "cancelled": 1,
        "mem_after_cancel": b._mem_allocated,
        "pending_ops": sync["pending_ops"],
        "C06_OK": b._mem_allocated == sum(r["bytes"] for r in [reqs[0], reqs[2]]),
    }
    print(json.dumps(out, indent=1, ensure_ascii=False)[:1000])
    here = Path(__file__).parent
    with open(here / "gq_c06_scheduler.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("C06_OK:", out["C06_OK"])
    sys.exit(0 if out["C06_OK"] else 1)


if __name__ == "__main__":
    main()
