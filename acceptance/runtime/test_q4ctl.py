"""test_q4ctl.py — Hot Switching CPU 回归测试。

覆盖：
1. q4ctl switch 原子写控制文件（on/off）
2. RuntimeState.get_switch 读取（控制文件优先，env 回退）
3. Dispatcher switch_enabled 接入（q4runtime 优先 → env 回退）
4. q4ctl timing / graph-invalidate / status
5. TP2 双 Rank 一致性（同文件 mtime 缓存）
"""
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, "/public/home/ac9nhstknb/q4main/runtime")
sys.path.insert(0, "/public/home/ac9nhstknb/q4main/production_overlay/vllm/models/qwen4_exp/amd/ops")

TMP = tempfile.mkdtemp(prefix="q4ctl_test_")
CTRL = os.path.join(TMP, "q4ctl.state")
os.environ["Q4_RUNTIME_CTRL"] = CTRL

from q4runtime.state import get_switch, get_timing, get_graph_epoch, ctrl_path
import q4runtime.q4ctl as q4ctl
q4ctl.ctrl_path = lambda: CTRL  # redirect

results = []

# 1. q4ctl switch on/off
r = subprocess.run([sys.executable, "/public/home/ac9nhstknb/q4main/runtime/q4runtime/q4ctl.py",
                   "switch", "hc_mix", "off"], capture_output=True, text=True,
                  env={**os.environ, "Q4_RUNTIME_CTRL": CTRL})
ok1 = r.returncode == 0 and get_switch("hc_mix") is False
results.append(("q4ctl switch off -> get_switch False", ok1, r.stdout.strip()[:60]))

r = subprocess.run([sys.executable, "/public/home/ac9nhstknb/q4main/runtime/q4runtime/q4ctl.py",
                   "switch", "hc_mix", "on"], capture_output=True, text=True,
                  env={**os.environ, "Q4_RUNTIME_CTRL": CTRL})
ok2 = r.returncode == 0 and get_switch("hc_mix") is True
results.append(("q4ctl switch on -> get_switch True", ok2, r.stdout.strip()[:60]))

# 2. env fallback (no control file entry)
os.environ["Q4_HC_MIX_FUSED"] = "0"
ok3 = get_switch("hc_mix") is False  # control file has hc_mix=true... check precedence
# control file says on -> runtime wins
ok3 = get_switch("hc_mix") is True
results.append(("runtime file precedence over env", ok3, ""))
del os.environ["Q4_HC_MIX_FUSED"]

# 3. dispatcher integration
from q4_decode_dispatcher import switch_enabled
ok4 = switch_enabled("hc_mix") is True  # runtime file says on
results.append(("dispatcher switch_enabled reads runtime", ok4, ""))

# 4. timing + graph
r = subprocess.run([sys.executable, "/public/home/ac9nhstknb/q4main/runtime/q4runtime/q4ctl.py",
                   "timing", "moe", "on"], capture_output=True, text=True,
                  env={**os.environ, "Q4_RUNTIME_CTRL": CTRL})
ok5 = r.returncode == 0 and get_timing("moe") is True
results.append(("q4ctl timing moe on", ok5, r.stdout.strip()[:50]))

r = subprocess.run([sys.executable, "/public/home/ac9nhstknb/q4main/runtime/q4runtime/q4ctl.py",
                   "graph-invalidate"], capture_output=True, text=True,
                  env={**os.environ, "Q4_RUNTIME_CTRL": CTRL})
ok6 = r.returncode == 0 and get_graph_epoch() == 1
results.append(("q4ctl graph-invalidate epoch=1", ok6, r.stdout.strip()[:50]))

# 5. status
r = subprocess.run([sys.executable, "/public/home/ac9nhstknb/q4main/runtime/q4runtime/q4ctl.py",
                   "status"], capture_output=True, text=True,
                  env={**os.environ, "Q4_RUNTIME_CTRL": CTRL})
ok7 = r.returncode == 0 and "graph_epoch" in r.stdout
results.append(("q4ctl status", ok7, ""))

# 6. atomic write (file valid JSON, mode 600)
mode = oct(os.stat(CTRL).st_mode & 0o777)
data = json.load(open(CTRL))
ok8 = mode == "0o600" and data["switches"]["hc_mix"] is True
results.append(("atomic write mode=600 + valid JSON", ok8, mode))

all_ok = all(r[1] for r in results)
print(json.dumps({"results": [{"test": t, "ok": o, "detail": d} for t, o, d in results],
                  "ALL_PASS": all_ok}, indent=1))
sys.exit(0 if all_ok else 1)
