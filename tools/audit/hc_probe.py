"""hc_probe.py — 安装态 HC 融合路径可用性探针（只读，GPU/DCU=0）。

导入顺序与 `serve6` 一致（torch → vllm_fl → vllm_fl._C → vllm 子模块），
避免非 serve 顺序下 `_C` 与 `_C_ops_registry` 的 schema 注册顺序差异造成假崩溃。

回答：
  Q1 安装态 hyperconnection 是否能拿到 hc_decode_fused（还是被 except 吞成 None）；
  Q2 libq4hc_gemv.so 在该环境的候选路径是否存在/可加载。
"""
import importlib
import json
import os
import sys

out = {}
out["python"] = sys.executable
out["site_packages"] = os.environ.get("HC_SP", "")
out["env_Q4_HC_FUSED"] = os.environ.get("Q4_HC_FUSED", "1")

for m in ("torch", "vllm_fl", "vllm_fl._C"):
    try:
        mod = importlib.import_module(m)
        out.setdefault("boot_imports", {})[m] = getattr(mod, "__file__", "builtin")
    except Exception as e:
        out.setdefault("boot_imports", {})[m] = "ERR %s: %s" % (type(e).__name__, e)

try:
    from vllm.models.qwen4_exp.amd import hyperconnection as hc
    out["import_ok"] = True
    out["hyperconnection_file"] = getattr(hc, "__file__", None)
    out["status"] = hc.hc_status()
except Exception as e:
    out["import_ok"] = False
    out["import_error"] = "%s: %s" % (type(e).__name__, e)

try:
    from vllm.models.qwen4_exp.amd.ops import hc_fused as hf
    out["hc_fused_file"] = getattr(hf, "__file__", None)
    out["hc_fused_fn"] = hf.hc_decode_fused is not None
    try:
        out["hc_lib_loaded"] = bool(hf._load())
    except Exception as e:
        out["hc_lib_loaded"] = "ERR %s: %s" % (type(e).__name__, e)
    from vllm.models.qwen4_exp.amd.ops import _libresolve as lr
    out["hc_lib_candidates"] = [
        {"src": s, "path": p, "exists": os.path.exists(p)}
        for s, p in lr.candidates("libq4hc_gemv.so", "Q4_HC_GEMM_SO")
    ]
    out["lib_state"] = lr.native_lib_resolution()
except Exception as e:
    out["hc_fused_error"] = "%s: %s" % (type(e).__name__, e)

print("HC_PROBE_JSON " + json.dumps(out, ensure_ascii=False, default=str))
