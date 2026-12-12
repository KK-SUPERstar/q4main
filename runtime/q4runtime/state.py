"""q4runtime.state — Qwen4 Runtime Hot Switching 状态面。

设计（用户技术路线）：
- 复用 Dispatcher 现有 switch_enabled()/stats 机制，不重造调度
- 控制面：本地控制文件（原子写：tmp+rename），TP2 双 Rank 共享文件系统
  在请求边界自然对齐（两 Rank 同一文件，同步读）
- 运行时读取：switch_enabled() 每次调用 stat 控制文件（cheap），
  mtime 变化才重载——零侵入热切换
- Graph 变更：graph_epoch 计数器+1，Graph 路径按需重新捕获
- 权重常驻：仅状态切换，不重启 Worker/不重载权重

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

_DEFAULT_CTRL = os.environ.get(
    "Q4_RUNTIME_CTRL",
    "/public/home/ac9nhstknb/q4tmp/q4ctl.state",
)

_LOCK = threading.Lock()
_CACHE = {"mtime": -1.0, "data": None}


def ctrl_path() -> str:
    return os.environ.get("Q4_RUNTIME_CTRL", _DEFAULT_CTRL)


def _read() -> dict:
    """读取控制文件（mtime 缓存——stat 廉价，未变不重载）。"""
    p = ctrl_path()
    try:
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
