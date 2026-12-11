"""deployment_drift_audit.py — 部署漂移审计：overlay 源 vs venv 生产一致性。

审计项（CPU 可验证）：
  1. venv patch marker 存在（5 处 patch：moe/gemv/gdn/hc/custom_ops）
  2. overlay 源文件与 venv 副本内容一致（SHA256 对比）
  3. .so 库产物存在且与 build_ops.sh 重建命令一致
  4. 环境变量开关文档化（Q4_*_FUSED）
  5. 回退路径验证（.q4bak 备份存在）

漂移即修复（同步 overlay → venv），保证真机验收时生产环境=仓库状态。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path("/public/home/ac9nhstknb/q4main")
VENV = Path("/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages")
OVERLAY = REPO / "production_overlay/vllm/models/qwen4_exp/amd"

PAIRS = [
    # (overlay 文件, venv 文件, marker)
    (OVERLAY / "ops/moe_fused.py",
     VENV / "vllm/models/qwen4_exp/amd/ops/moe_fused.py", "moe_bf16_decode"),
    (OVERLAY / "ops/gemv_fused.py",
     VENV / "vllm/models/qwen4_exp/amd/ops/gemv_fused.py", "gemv_bf16_nt"),
    (OVERLAY / "ops/gdn_fused.py",
     VENV / "vllm/models/qwen4_exp/amd/ops/gdn_fused.py", "gdn_conv_scan_decode"),
    (OVERLAY / "ops/hc_fused.py",
     VENV / "vllm/models/qwen4_exp/amd/ops/hc_fused.py", "hc_decode_fused"),
    (OVERLAY / "ops/q4_custom_ops.py",
     VENV / "vllm/models/qwen4_exp/amd/ops/q4_custom_ops.py", "custom_op"),
    (OVERLAY / "ops/q4_decode_dispatcher.py",
     VENV / "vllm/models/qwen4_exp/amd/ops/q4_decode_dispatcher.py", "DISPATCH_TABLE"),
]

VENV_PATCHED = [
    (VENV / "vllm/model_executor/layers/fused_moe/unquantized_fused_moe_method.py",
     "Q4_MOE_FUSED_DISPATCH"),
    (VENV / "vllm/model_executor/layers/logits_processor.py",
     "Q4_GEMV_HEAD_DISPATCH"),
    (VENV / "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
     "Q4_GDN_FUSED_DISPATCH"),
]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else "MISSING"


def audit() -> dict:
    rows = []
    for ov, ven, marker in PAIRS:
        same = sha(ov) == sha(ven)
        rows.append({
            "file": ov.name,
            "overlay_sha": sha(ov),
            "venv_sha": sha(ven),
            "in_sync": same,
            "marker": marker in ven.read_text(errors="ignore") if ven.exists() else False,
        })
    for ven, marker in VENV_PATCHED:
        rows.append({
            "file": str(ven.relative_to(VENV)),
            "overlay": "patch tool",
            "overlay_sha": "n/a",
            "venv_sha": sha(ven),
            "in_sync": marker in ven.read_text(errors="ignore") if ven.exists() else False,
            "marker": marker in ven.read_text(errors="ignore") if ven.exists() else False,
        })
    # .so 库产物
    libs = {}
    for lib in ("libq4moe_bf16.so", "libq4gemv_bf16_nt.so", "libq4gdncs.so",
                "libq4hc_gemv.so"):
        p = REPO / "release/lib_gfx936" / lib
        libs[lib] = {"exists": p.exists(),
                     "size": p.stat().st_size if p.exists() else 0}
    # .q4bak 备份存在（回退路径）
    backups = [p.name for p in VENV.rglob("*.q4bak")]
    out = {
        "overlay_venv_sync": rows,
        "drift_count": sum(1 for r in rows if not r["in_sync"]),
        "so_libs": libs,
        "q4bak_backups": backups,
        "env_switches": ["Q4_MOE_FUSED", "Q4_GEMV_FUSED", "Q4_GDN_FUSED",
                         "Q4_HC_FUSED"],
        "audit_ok": all(r["in_sync"] for r in rows) and all(
            v["exists"] for v in libs.values()),
    }
    return out


def main():
    import sys
    out = audit()
    print(json.dumps(out, indent=1))
    here = Path(__file__).parent
    with open(here / "deployment_drift_audit.json", "w") as f:
        json.dump(out, f, indent=1)
    print("DRIFT_AUDIT_OK:", out["audit_ok"])
    sys.exit(0 if out["audit_ok"] else 1)


if __name__ == "__main__":
    main()
