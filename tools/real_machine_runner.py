"""real_machine_runner.py — 真机重启一键执行（自动化，减少人工错误）。

真机授权后一条命令执行完整流程（REAL_MACHINE_FAILURE_LOG.md §重启流程）：
  Phase 0: 核对 nvidia/hyperconnection.py 锚点（--check）
  Phase 1: 应用 CUTLASS 修复（幂等+备份）
  Phase 2: 启动 serve（engram-config + BF16 TP2 0.92）
  Phase 3: 监控（权重加载 → warmup → KV 写 → API 就绪）
  Phase 4: 验收（API smoke test → 记录证据）

用法（真机 venv）：
  python real_machine_runner.py [--dry-run]
  --dry-run: 只执行 Phase 0/1（锚点核对+patch），不启动 serve
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/public/home/scnlt6gwid/q4main")
HYPCON = Path("/root/private_data/qwen4_vllm/venv310/lib/python3.10/site-packages/"
              "vllm/models/qwen4_exp/nvidia/hyperconnection.py")
PATCH_TOOL = REPO / "tools/apply_cutlass_fix.py"
SERVE_LOG = Path("/public/home/scnlt6gwid/q4tmp/serve_runner.log")
START_SH = Path("/public/home/scnlt6gwid/q4tmp/start_runner.sh")


def phase0_check_anchor() -> dict:
    """核对 nvidia/hyperconnection.py 真实锚点（仅真机可访问）。"""
    try:
        exists = HYPCON.exists()
    except PermissionError:
        return {"phase": 0, "ok": False,
                "why": "path only accessible on real machine (CPU dry-run expected)"}
    if not exists:
        return {"phase": 0, "ok": False, "why": "file missing (path may differ)"}
    r = subprocess.run([sys.executable, str(PATCH_TOOL), "--check", str(HYPCON)],
                      capture_output=True, text=True, timeout=120)
    out = r.stdout.strip()
    ok = r.returncode == 0
    return {"phase": 0, "ok": ok, "anchor": out,
            "already_patched": "already patched" in out}


def phase1_apply_patch(dry: bool) -> dict:
    """应用 CUTLASS 修复（幂等+备份）。"""
    if dry:
        return {"phase": 1, "ok": True, "dry_run": True}
    r = subprocess.run([sys.executable, str(PATCH_TOOL), str(HYPCON)],
                      capture_output=True, text=True, timeout=120)
    return {"phase": 1, "ok": r.returncode == 0, "out": r.stdout.strip()[:150]}


def phase2_start_serve() -> dict:
    """启动 serve（engram-config + BF16 TP2 0.92）。"""
    script = """#!/bin/bash
source /opt/dtk/env.sh 2>/dev/null
export VLLM_WORKER_MULTIPROC_METHOD=spawn
cd /public/home/scnlt6gwid/qwen4_vllm
nohup venv310/bin/vllm serve model_qwen4_exp \
  --trust-remote-code --served-model-name qwen4 --port 8100 \
  --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 8192 \
  --gpu-memory-utilization 0.92 --enforce-eager \
  --engram-config '{"cpu_offload": false}' \
  > /public/home/scnlt6gwid/q4tmp/serve_runner.log 2>&1 &
echo "serve_pid=$!"
"""
    START_SH.write_text(script)
    r = subprocess.run(["bash", str(START_SH)], capture_output=True, text=True, timeout=60)
    return {"phase": 2, "ok": r.returncode == 0, "out": r.stdout.strip()[:100]}


def phase3_monitor(timeout_s: int = 600) -> dict:
    """监控日志：权重加载 → warmup → Worker 错误 → API 就绪。

    增强：grep Worker_TP ERROR（worker 级崩溃——主日志 tail 可能滞后）。
    """
    deadline = time.time() + timeout_s
    stage = "starting"
    while time.time() < deadline:
        if SERVE_LOG.exists():
            full = subprocess.run(["cat", str(SERVE_LOG)],
                                 capture_output=True, text=True).stdout
            # worker 级崩溃（cutlass/其他 NVIDIA-only import）
            if "ModuleNotFoundError" in full or "WorkerProc hit an exception" in full \
                    or "Worker failed with error" in full:
                err = [l for l in full.splitlines()
                       if "Error" in l or "ModuleNotFound" in l][-3:]
                return {"phase": 3, "ok": False, "stage": "worker_crash",
                        "errors": [e[:150] for e in err]}
            if "Application startup complete" in full or "Uvicorn running" in full:
                return {"phase": 3, "ok": True, "stage": "api_ready"}
            if "Engine core initialization failed" in full:
                return {"phase": 3, "ok": False, "stage": "engine_failed"}
            if "Loading safetensors" in full:
                stage = "weights_loading"
            elif "warmup" in full.lower() or "Warmed" in full:
                stage = "warmup"
        time.sleep(15)
    return {"phase": 3, "ok": False, "stage": "timeout", "last": stage}


def phase4_smoke() -> dict:
    """API smoke test（生成请求）。"""
    try:
        import urllib.request
        req = urllib.request.Request(
            "http://127.0.0.1:8100/v1/chat/completions",
            data=json.dumps({"model": "qwen4",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 8}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read())
        return {"phase": 4, "ok": True,
                "text": body["choices"][0]["message"]["content"][:60]}
    except Exception as e:
        return {"phase": 4, "ok": False, "error": str(e)[:120]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    results = []
    # Phase 0/1（CPU 可预演：dry-run 只核对逻辑）
    results.append(phase0_check_anchor())
    if a.dry_run:
        results.append(phase1_apply_patch(dry=True))
        out = {"phases": results, "overall": "DRY_RUN_DONE",
               "note": "真机应用+serve+监控+验收 = BLOCKED-HW（授权后去 --dry-run）"}
        print(json.dumps(out, indent=1, ensure_ascii=False)[:1200])
        return 0
    if not results[0]["ok"] and not results[0].get("already_patched"):
        print(json.dumps({"error": "anchor check failed - manual review needed"}, indent=1))
        return 2
    results.append(phase1_apply_patch(dry=False))
    results.append(phase2_start_serve())
    results.append(phase3_monitor())
    if results[-1]["ok"]:
        results.append(phase4_smoke())
    out = {"phases": results,
           "overall": "PASS" if all(r.get("ok") for r in results) else "FAIL",
           "note": "真机一键流程；证据：serve 日志+API 响应"}
    print(json.dumps(out, indent=1, ensure_ascii=False)[:2000])
    here = Path(__file__).parent
    with open(here / "real_machine_runner_result.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    return 0 if out["overall"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
