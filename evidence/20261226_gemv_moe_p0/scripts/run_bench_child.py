#!/usr/bin/env python3
import os, sys
from pathlib import Path
E4 = Path("/root/q4-release/evidence/20261226_moe_gemv_p0")
raw = (E4 / "env" / "prod_environ.bin").read_bytes().decode("utf-8", errors="surrogateescape")
env = {}
for kv in raw.split("\0"):
    if "=" in kv:
        k, v = kv.split("=", 1)
        env[k] = v
# Isolate benchmark strictly to physical GPU0; do not inherit prod-only runtime state mutations
for k in ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
    env[k] = "0"
env["E4_DIR"] = str(E4)
env["BENCH_DEV"] = "0"
env["MOE_NLAYERS"] = os.environ.get("MOE_NLAYERS", "16")
env["PYTHONUNBUFFERED"] = "1"
q4py = "/root/q4-release/q4home/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10"
os.chdir(str(E4))
os.execve(q4py, [q4py, str(E4 / "scripts" / "bench_moe_gemv.py")], env)
