"""q4runtime.state — Qwen4 Runtime Hot Switching 状态面。

TP2 graph serving can pin a launch snapshot through Q4_RUNTIME_SNAPSHOT_JSON.
File changes are staged for the next launch. The epoch is a control-file
revision and does not invalidate an existing graph.

控制文件 schema（JSON，原子写）：
{
  "switches": {"hc_mix": true, "moe_up_gate": true, ...},
  "timing": {"hc": false, "moe": false},
  "graph_epoch": 0,
  "version": 1
}
"""
from __future__ import annotations

import json
import os
import threading


def _launch_snapshot():
    raw = os.environ.get("Q4_RUNTIME_SNAPSHOT_JSON")
    if raw is None:
        return None
    try:
        value = json.loads(raw)
    except ValueError:
        value = None
    return value if isinstance(value, dict) else {}


_LAUNCH_SNAPSHOT = _launch_snapshot()

_DEFAULT_CTRL = os.environ.get(
    "Q4_RUNTIME_CTRL",
    "/public/home/scnlt6gwid/q4tmp/q4ctl.state",
)

_LOCK = threading.Lock()
_CACHE = {"mtime": -1.0, "data": None}


def ctrl_path() -> str:
    return os.environ.get("Q4_RUNTIME_CTRL", _DEFAULT_CTRL)


def _read(*, live: bool = False) -> dict:
    """读取控制文件（mtime 缓存——stat 廉价，未变不重载）。"""
    if not live and _LAUNCH_SNAPSHOT is not None:
        return _LAUNCH_SNAPSHOT
    p = ctrl_path()
    try:
        import torch
        if torch.compiler.is_compiling():
            raise OSError("compile-guard")  # Q4-COMPILE-GUARD: no stat during AOT
        mtime = os.path.getmtime(p)
    except OSError:
        return {"switches": {}, "timing": {}, "graph_epoch": 0, "version": 1}
    with _LOCK:
        if _CACHE["data"] is not None and _CACHE["mtime"] == mtime:
            return _CACHE["data"]
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return {"switches": {}, "timing": {}, "graph_epoch": 0, "version": 1}
    with _LOCK:
        _CACHE["mtime"] = mtime
        _CACHE["data"] = data
    return data


def get_switch(op: str):
    """运行时开关：控制文件优先，env 回退（Q4_*_FUSED）。"""
    data = _read()
    sw = data.get("switches", {})
    if op in sw:
        return bool(sw[op])
    # env 回退（保持现有行为）
    env = os.environ.get("Q4_" + op.upper().replace("-", "_") + "_FUSED", "1")
    return env not in ("0", "false", "False")


def get_timing(op: str) -> bool:
    """计时开关（运行时）。"""
    return bool(_read().get("timing", {}).get(op, False))


def get_graph_epoch() -> int:
    return int(_read().get("graph_epoch", 0))


def get_stats_path() -> str:
    """stats 文件路径（q4ctl stats 读取）。"""
    return os.environ.get(
        "Q4_RUNTIME_STATS",
        os.path.join(os.path.dirname(ctrl_path()), "q4ctl.stats"),
    )
