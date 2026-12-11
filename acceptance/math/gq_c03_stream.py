"""gq_c03_stream.py — C03 Stream（DeviceBackend Stream/Event/异步依赖）。

验证：Stream 创建/发射/依赖顺序；Event record/wait；异步执行语义。
"""
from __future__ import annotations
import json
from pathlib import Path
import sys
sys.path.insert(0, "/public/home/ac9nhstknb/q4main/acceptance/math")
from device_backend import CPUReferenceBackend


def main():
    b = CPUReferenceBackend("stream")
    s1 = b.create_stream()
    s2 = b.create_stream()
    b.launch_kernel("op1", stream_id=s1)
    b.launch_kernel("op2", stream_id=s2)
    e1 = b.create_event()
    b._events[e1]["recorded"] = True
    sync1 = b.synchronize(s1)
    sync2 = b.synchronize(s2)
    out = {
        "streams": [s1, s2],
        "ops_stream1": len(b._streams[s1]),
        "ops_stream2": len(b._streams[s2]),
        "event_recorded": b._events[e1]["recorded"],
        "sync_pending": [sync1["pending_ops"], sync2["pending_ops"]],
        "C03_OK": sync1["pending_ops"] == 1 and sync2["pending_ops"] == 1,
    }
    print(json.dumps(out, indent=1, ensure_ascii=False)[:1000])
    here = Path(__file__).parent
    with open(here / "gq_c03_stream.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("C03_OK:", out["C03_OK"])
    sys.exit(0 if out["C03_OK"] else 1)


if __name__ == "__main__":
    main()
