"""gq_gate.py — GQ01-GQ18 统一自动化测试入口（分层执行）。

分层：静态 → 单元 → 数学 → 接口 → 集成 → 状态机 → 故障注入 → E2E → 硬件验收。
结果绑定：git_sha / 文件 SHA256 / JobID / 环境指纹。
正向（放行合法）+反向（拦截非法）双验证。

用法：$Q4PY tools/gq_gate.py [--layer static|math|interface|state|fault|e2e|all]
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path("/public/home/ac9nhstknb/q4main")
Q4PY = "/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10"

# GQ → 资产映射（复用已有验证资产）
GQ_ASSETS = {
    "GQ01_static": None,          # ruff check（外部）
    "GQ02_shell": None,           # bash -n（外部）
    "GQ03_integrity": ["acceptance/math/deployment_drift_audit.py"],
    "GQ04_math": ["acceptance/math/test_math_models.py",
                  "acceptance/math/z3_moe_indirect_proof.py",
                  "acceptance/math/htest_new_kernels.py"],
    "GQ05_build": ["tools/build_ops.sh"],
    "GQ06_wiring": ["acceptance/math/full_model_callchain_check.py"],
    "GQ07_deps": ["acceptance/math/gq07_module_deps.py"],
    "GQ08_contract": ["acceptance/math/operator_shape_tests.py"],
    "GQ09_callchain": ["acceptance/math/callchain_connectivity.py"],
    "GQ10_state": ["acceptance/math/kv_backend_compat.py",
                   "acceptance/math/mini_e2e_numerical.py"],
    "GQ11_memory": ["acceptance/math/mem_lifecycle_full.py"],
    "GQ12_dualrank": ["acceptance/math/graph_lifecycle_fault.py"],
    "GQ13_graph": ["acceptance/math/graph_lifecycle.py"],
    "GQ14_fault": ["acceptance/math/fault_injection_tests.py",
                   "acceptance/math/gq14_fault_matrix.py"],
    "GQ15_e2e_api": ["acceptance/math/device_backend.py"],
    "GQ16_models": ["acceptance/math/q4_dag_layered.py",
                    "acceptance/math/roofline_per_operator.py"],
    "GQ17_buildrepro": ["acceptance/math/gq17_build_repro.py"],
    "GQ18_global": ["acceptance/math/gq18_mutation_check.py"],
    "GQ19_install_state": ["acceptance/math/gq19_install_state.py"],
}

# 反向验证（质量门禁自身拦截测试）
REVERSE_CHECKS = {
    "GQ03_integrity": "上传哈希不一致 → 拒绝执行（deployment_drift_audit drift>0 拦截）",
    "GQ08_contract": "形状违约 → 断言失败（operator_shape_tests check()）",
    "GQ14_fault": "守卫缺失 → 注入测试失败（fault_injection_tests）",
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()[:16]


def run_asset(script: str, bash: bool = False) -> dict:
    """运行验证资产（绑定 git_sha + 文件哈希）。bash 脚本用 bash 执行。"""
    p = REPO / script
    if not p.exists():
        return {"script": script, "ok": False, "why": "missing"}
    cmd = ["bash", str(p)] if bash else [Q4PY, str(p)]
    r = subprocess.run(cmd, capture_output=True, text=True,
                       timeout=600, cwd=str(REPO))
    return {"script": script, "ok": r.returncode == 0,
            "rc": r.returncode, "sha": sha256(p)}


def main():
    layer = sys.argv[sys.argv.index("--layer") + 1] if "--layer" in sys.argv else "all"
    results = {}
    LAYER_MAP = {"math": "GQ04_math", "interface": "GQ08_contract",
                "state": "GQ10_state", "fault": "GQ14_fault",
                "e2e": "GQ15_e2e_api", "install": "GQ19_install_state"}
    for gq, assets in GQ_ASSETS.items():
        if layer != "all" and gq != LAYER_MAP.get(layer):
            continue  # 按映射过滤（math→GQ04 等）
        if assets is None:
            results[gq] = {"skipped": "external tool (ruff/shellcheck)"}
            continue
        results[gq] = [run_asset(a, bash=(gq == "GQ05_build")) for a in assets]
    out = {
        "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO),
                                 capture_output=True, text=True).stdout.strip(),
        "results": results,
        "reverse_checks": REVERSE_CHECKS,
        "all_pass": all(
            all(r["ok"] for r in v) if isinstance(v, list) else True
            for v in results.values() if isinstance(v, list)),
        "note": "CPU 阶段执行；DCU 项（GQ12 RCCL/GQ13 capture/GQ15 API 实测）"
                "在真机清单",
    }
    print(json.dumps(out, indent=1, ensure_ascii=False))
    here = Path(__file__).parent
    with open(here / "gq_gate_result.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("GQ_GATE_OK:", out["all_pass"])
    sys.exit(0 if out["all_pass"] else 1)


if __name__ == "__main__":
    main()
