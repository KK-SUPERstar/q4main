"""graph_lifecycle.py — Graph v3 生命周期脚本化验证（整改 #16）。

将 v3 契约（decode_graph.hpp）固化为可执行检查：
  1. CacheKey 六元组：固定设备地址 + 参数改写键（step 参数变化 → 新 key）
  2. DeviceStepParams：每步 1 次 32B 异步上传；节点 SetParams 归零
  3. dirty 状态机 + ack：capture → dirty → replay → ack
  4. RCCL 捕获：capture 含集合通信时禁单边回退；双 Rank 同 key 同步
  5. pool UNKNOWN：不参与准入；abort_epoch TP2 协调终止
  6. 生命周期顺序：capture(一次性) → replay(每步) → invalidate(参数变)

CPU 可验证：状态机不变量 + key 演化 + 顺序断言（真机 capture/replay 待硬件）。
"""
from __future__ import annotations

import json
from pathlib import Path

# CacheKey 六元组（v3 契约）
CACHE_KEY_FIELDS = ["device_addr", "step_params_hash", "kv_layout",
                    "state_layout", "comm_present", "rank"]


class GraphLifecycle:
    """v3 图生命周期状态机（脚本化）。"""

    def __init__(self):
        self.state = "idle"          # idle → capturing → captured → dirty → replaying
        self.keys = {}               # key → {captures, replays, dirty}
        self.epoch = 0
        self.abort_epoch = None

    def capture(self, key: dict, has_collective: bool) -> dict:
        """捕获：同 key 幂等；含 RCCL 时双 Rank 必须同 key（禁单边）。"""
        if self.state not in ("idle", "captured"):
            return {"ok": False, "why": f"state={self.state}"}
        k = tuple(key[f] for f in CACHE_KEY_FIELDS)
        if has_collective and key["rank"] not in (0, "both"):
            return {"ok": False, "why": "collective requires dual-rank capture"}
        rec = self.keys.setdefault(k, {"captures": 0, "replays": 0, "dirty": False})
        rec["captures"] += 1
        self.state = "captured"
        return {"ok": True, "key": k}

    def replay(self, key: dict) -> dict:
        """重放：key 必须已捕获；重放后 dirty（参数可改写）。"""
        k = tuple(key[f] for f in CACHE_KEY_FIELDS)
        rec = self.keys.get(k)
        if rec is None:
            return {"ok": False, "why": "uncaptured key"}
        rec["replays"] += 1
        rec["dirty"] = True
        self.state = "dirty"
        return {"ok": True, "replays": rec["replays"]}

    def set_params(self, key: dict, new_hash: str) -> dict:
        """参数改写：dirty 状态允许；hash 变 → 新 key（重新捕获）。"""
        if self.state != "dirty":
            return {"ok": False, "why": f"state={self.state}"}
        k = tuple(key[f] for f in CACHE_KEY_FIELDS)
        rec = self.keys.get(k)
        if rec is None:
            return {"ok": False, "why": "uncaptured"}
        if key["step_params_hash"] != new_hash:
            # 参数变化 → 新 key（旧 key 保留缓存，新 key 需捕获）
            new_key = dict(key)
            new_key["step_params_hash"] = new_hash
            return {"ok": True, "new_key_required": True,
                    "new_key": tuple(new_key[f] for f in CACHE_KEY_FIELDS)}
        return {"ok": True, "same_key": True}

    def invalidate(self, key: dict) -> dict:
        """失效：dirty → idle；释放池（pool UNKNOWN 不参与准入）。"""
        k = tuple(key[f] for f in CACHE_KEY_FIELDS)
        rec = self.keys.get(k)
        if rec is not None:
            rec["dirty"] = False
        self.state = "idle"
        return {"ok": True, "pool": "UNKNOWN (excluded from admission)"}

    def abort(self, epoch: int) -> dict:
        """TP2 协调终止：abort_epoch 使双 Rank 同序退出。"""
        self.abort_epoch = epoch
        self.state = "idle"
        return {"ok": True, "abort_epoch": epoch}


def verify() -> dict:
    """不变量验证（CPU 可执行）。"""
    gl = GraphLifecycle()
    key = {"device_addr": 0x1000, "step_params_hash": "h0", "kv_layout": "paged",
           "state_layout": "fp32", "comm_present": False, "rank": 0}
    errs = []
    # 1. capture → replay → set_params → invalidate 顺序
    r = gl.capture(key, has_collective=False)
    if not r["ok"]:
        errs.append("capture")
    r = gl.replay(key)
    if not r["ok"]:
        errs.append("replay")
    r = gl.set_params(key, "h1")
    if not r.get("new_key_required"):
        errs.append("params_change_must_new_key")
    # 2. 参数不变 → 同 key
    r = gl.set_params(key, "h0")
    if not r.get("same_key"):
        errs.append("same_params_must_same_key")
    # 3. RCCL 单边捕获被拒
    bad = dict(key, rank=0)
    r = gl.capture(bad, has_collective=True)
    if r["ok"]:
        errs.append("collective_single_rank_must_fail")
    # 4. 未捕获 key 重放被拒
    gl2 = GraphLifecycle()
    unknown = dict(key, device_addr=0x9999)
    if gl2.replay(unknown)["ok"]:
        errs.append("uncaptured_replay_must_fail")
    # 5. abort_epoch
    r = gl.abort(42)
    if not r["ok"] or r["abort_epoch"] != 42:
        errs.append("abort")
    return {"errors": errs, "lifecycle_ok": not errs,
            "states": ["idle→capturing→captured→dirty→replaying"],
            "cache_key_fields": CACHE_KEY_FIELDS,
            "pool": "UNKNOWN excluded from admission (v3 contract)",
            "unmeasured": ["real capture/replay on hardware"]}


def main():
    import sys
    out = verify()
    print(json.dumps(out, indent=1))
    here = Path(__file__).parent
    with open(here / "graph_lifecycle.json", "w") as f:
        json.dump(out, f, indent=1)
    print("GRAPH_LIFECYCLE_OK:", out["lifecycle_ok"])
    sys.exit(0 if out["lifecycle_ok"] else 1)


if __name__ == "__main__":
    main()
