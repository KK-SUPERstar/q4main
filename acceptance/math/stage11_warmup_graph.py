"""stage11_warmup_graph.py — 执行链环节11：模型预热及 Graph 捕获验证。

CPU 可闭合：DeviceBackend 预热序列（graph capture 前 kernel 预热）+
v3 生命周期（capture/replay）。真机 capture 实测=BLOCKED-HW。
"""
from __future__ import annotations
import json
from pathlib import Path
import sys
sys.path.insert(0, "/public/home/ac9nhstknb/q4main/acceptance/math")
from device_backend import CPUReferenceBackend


def main():
    b = CPUReferenceBackend("warmup")
    # 预热：capture 前发射典型 decode kernel（模拟预热）
    for op in ("hc_mix", "gdn_conv_scan", "moe_up_gate", "lm_head_gemv"):
        b.launch_kernel(op, stream_id=0)
    warm_ops = len(b._streams[0])
    # Graph 捕获（v3 生命周期）
    gid = b.graph_capture(lambda bb: bb.launch_kernel("graph_node", stream_id=0))
    replay = b.graph_replay(gid)
    invalidate_state = b._graph_pool[gid]["dirty"]  # replay 设 dirty 标志
    out = {
        "warmup_ops": warm_ops,
        "graph_captured": b._graph_pool[gid]["state"] == "captured",
        "graph_replayed": replay["replayed"],
        "state_after_replay": b._graph_pool[gid]["state"],
        "STAGE11_OK": warm_ops == 4 and replay["replayed"] and invalidate_state,
        "note": "CPU 模拟预热+capture；真实 gfx936 capture = BLOCKED-HW",
    }
    print(json.dumps(out, indent=1, ensure_ascii=False)[:1000])
    here = Path(__file__).parent
    with open(here / "stage11_warmup_graph.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("STAGE11_OK:", out["STAGE11_OK"])
    sys.exit(0 if out["STAGE11_OK"] else 1)


if __name__ == "__main__":
    main()
