"""q4ctl — Qwen4 Runtime 热切换命令行工具。

用法：
  q4ctl switch <op> <on|off>     # 运行时开关 HC/MoE/GDN/GEMV/QSA 实现
  q4ctl timing <op> <on|off>     # 开启/关闭计时
  q4ctl stats [op]               # 读取统计（op 省略=全部）
  q4ctl stats-clear              # 清空统计
  q4ctl graph-invalidate         # prepare a new graph epoch for the next launch
  q4ctl status                   # 查看当前状态

安全：仅本地文件控制面（原子写），无代码执行接口；
控制文件权限 600，仅本用户可写。TP2 双 Rank 共享同一控制文件。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from q4runtime.state import ctrl_path, _read  # noqa: E402

SWITCH_OPS = ("hc_mix", "moe_up_gate", "moe_down", "gdn_conv_scan",
              "lm_head_gemv", "qsa")
TIMING_OPS = ("hc", "moe", "gdn", "gemv", "qsa")


def _atomic_write(data: dict) -> None:
    p = ctrl_path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(p), prefix=".q4ctl.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)  # 仅本用户可读写
        os.replace(tmp, p)  # 原子替换（TP2 双 Rank 读到一致状态）
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def cmd_switch(op: str, val: str) -> int:
    if op not in SWITCH_OPS:
        print("unknown op:", op, "available:", SWITCH_OPS)
        return 2
    on = val in ("on", "1", "true", "True")
    data = _read(live=True)
    data.setdefault("switches", {})[op] = on
    data["version"] = data.get("version", 1) + 1
    _atomic_write(data)
    print(f"switch {op} = {'ON' if on else 'OFF'} (staged; restart TP2 graph service to apply)")
    return 0


def cmd_timing(op: str, val: str) -> int:
    if op not in TIMING_OPS:
        print("unknown op:", op, "available:", TIMING_OPS)
        return 2
    on = val in ("on", "1", "true", "True")
    data = _read(live=True)
    data.setdefault("timing", {})[op] = on
    data["version"] = data.get("version", 1) + 1
    _atomic_write(data)
    print(f"timing {op} = {'ON' if on else 'OFF'} (staged; restart TP2 graph service to apply)")
    return 0


def cmd_graph_invalidate() -> int:
    data = _read(live=True)
    data["graph_epoch"] = int(data.get("graph_epoch", 0)) + 1
    data["version"] = data.get("version", 1) + 1
    _atomic_write(data)
    print(f"graph epoch={data['graph_epoch']} staged; restart TP2 graph service to apply")
    return 0


def cmd_status() -> int:
    data = _read(live=True)
    print(json.dumps(data, indent=1, ensure_ascii=False))
    return 0


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    cmd = sys.argv[1]
    if cmd == "switch" and len(sys.argv) == 4:
        return cmd_switch(sys.argv[2], sys.argv[3])
    if cmd == "timing" and len(sys.argv) == 4:
        return cmd_timing(sys.argv[2], sys.argv[3])
    if cmd == "graph-invalidate":
        return cmd_graph_invalidate()
    if cmd == "status":
        return cmd_status()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
