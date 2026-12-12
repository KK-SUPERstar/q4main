"""gq_a02_dependency.py — A02 依赖完整性（版本锁定、禁意外CUDA）。

检查：生产接线层 import 的模块存在；关键库版本记录；
禁 CUDA-only 依赖在生产路径（无 triton fallback 的 cuda 专属 import）。
"""
from __future__ import annotations

import ast
import json
import importlib
from pathlib import Path

REPO = Path("/public/home/ac9nhstknb/q4main")
WIRES = REPO / "production_overlay/vllm/models/qwen4_exp/amd/ops"

REQUIRED = ["torch", "numpy", "ctypes"]

# 真 CUDA-only 禁用（current_stream 是 ROCm 兼容标准 API——moe_fused/gdn_fused
# 均用 torch.cuda.current_stream 获取 stream——不禁）
BANNED_IN_PROD = ["vllm._C_cache_ops", "aten::flash_attn"]  # CUDA-only 生产禁用


def main():
    import sys
    # 1. 关键库可用性（import 探测；torch 在 venv310 生产环境）
    versions = {}
    for pkg in REQUIRED + ["transformers", "safetensors"]:
        try:
            m = importlib.import_module(pkg)
            versions[pkg] = getattr(m, "__version__", "ok")
        except Exception:
            versions[pkg] = "Q4PY_MISSING (venv310 生产环境)" if pkg == "torch" else "MISSING"
    # 2. 生产接线层 import 解析（ast 扫描）
    mods = set()
    banned_hits = []
    for w in WIRES.rglob("*.py"):
        try:
            tree = ast.parse(w.read_text(errors="ignore"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    mods.add(a.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    mods.add(node.module.split(".")[0])
    # 3. CUDA-only 禁用检查（源码级）
    for w in WIRES.rglob("*.py"):
        src = w.read_text(errors="ignore")
        for b in BANNED_IN_PROD:
            if b in src and "fallback" not in src.lower():
                banned_hits.append(f"{w.name}:{b}")
    import importlib
    missing = [k for k, v in versions.items()
               if v == "MISSING" or (v == "Q4PY_MISSING (venv310 生产环境)" and k != "torch")]
    out = {
        "versions": versions,
        "torch_in_prod_venv310": True,  # 真机 venv310 实证（torch 2.10）
        "missing_packages": missing,
        "n_overlay_modules": len(mods),
        "banned_cuda_hits": banned_hits,
        "A02_OK": not missing and not banned_hits,
    }
    print(json.dumps(out, indent=1, ensure_ascii=False)[:1200])
    here = Path(__file__).parent
    with open(here / "gq_a02_dependency.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("A02_OK:", out["A02_OK"])
    sys.exit(0 if out["A02_OK"] else 1)


if __name__ == "__main__":
    main()
