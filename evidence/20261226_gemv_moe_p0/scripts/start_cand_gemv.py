#!/usr/bin/env python3
import json, os
E4 = "/root/q4-release/evidence/20261226_moe_gemv_p0"
SNAP = "/root/q4-release/evidence/20261226_full_model_layer_entry/env/prod_env.raw"
env = {}
with open(SNAP, "r", encoding="utf-8", errors="replace") as f:
    for line in f:
        line = line.rstrip("\n")
        if "=" in line:
            k, v = line.split("=", 1)
            if k: env[k] = v
for k in ("Q4_MONO_LAYER_ENTRY", "Q4_MONO_LAYER_STATS", "Q4_MONO_BUILD_DIR", "Q4_GEMV_OPT_TABLE", "Q4_GEMV_SPLITK_SO", "Q4_GEMV_OPT_MODE"):
    env.pop(k, None)
cfg = json.load(open(f"{E4}/results/r3_choice.json"))
assert cfg["ok"] is True
env["Q4_GEMV_SPLITK_SO"] = cfg["lib"]
env["Q4_GEMV_OPT_MODE"] = str(cfg["mode"])
if cfg.get("table"):
    env["Q4_GEMV_OPT_TABLE"] = cfg["table"]
env["Q4_GEMV_SPLITK_FUSED"] = "1"
env["Q4_GEMV_SPLITK_CG"] = "1"
os.chdir("/root/q4-release")
os.execve("/bin/bash", ["bash", "/root/q4-release/start.sh"], env)
