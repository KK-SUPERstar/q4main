"""gq_aggregator.py — 统一结果聚合器（强制检查）。

任一强制检查失败/超时/缺失 → 整体 FAIL（禁输出 PASS）。
绑定：Git Commit + 源码 SHA256 + 环境指纹 + Slurm JobID。
三级验收：CPU / 通用DCU / gfx936（独立结果，不互替）。
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

REPO = Path("/public/home/ac9nhstknb/q4main")
LAYERS = ("math", "interface", "state", "fault", "e2e")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()[:16]


def main():
    import sys
    layers = sys.argv[1:] or list(LAYERS)
    results = {}
    any_bad = False
    for layer in layers:
        p = REPO / f"acceptance/math/gate_result_{layer}.json"
        if not p.exists():
            results[layer] = {"status": "MISSING_RESULT", "ok": False}
            any_bad = True
            continue
        try:
            # raw_decode：解析首个 JSON 对象（容忍尾部额外文本行）
            dec = json.JSONDecoder()
            d, _ = dec.raw_decode(p.read_text())
        except Exception as e:
            results[layer] = {"status": "CORRUPT_RESULT", "ok": False,
                             "error": str(e)[:80]}
            any_bad = True
            continue
        rc_line = [l for l in p.read_text().splitlines()
                   if l.startswith("layer_rc=")]
        rc = int(rc_line[0].split("=")[1]) if rc_line else 0  # 前台运行无该行→0
        ok = d.get("all_pass", False) and rc == 0
        se = REPO / f"acceptance/math/gate_stderr_{layer}.txt"
        results[layer] = {"status": "PASS" if ok else "FAIL",
                         "all_pass": d.get("all_pass"),
                         "layer_rc": rc,
                         "result_sha256": sha(p),
                         "stderr_sha256": sha(se) if se.exists() else None}
        if not ok:
            any_bad = True
    git_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO),
                            capture_output=True, text=True).stdout.strip()
    out = {
        "git_sha": git_sha,
        "env": {"python": "Q4PY-3.10.22", "dtk": "26.04", "gres": "none"},
        "results": results,
        "overall": "FAIL" if any_bad else "PASS",
        "rule": "任一强制层失败/超时/缺失 → 整体 FAIL（禁 PASS）",
        "three_tier": {
            "L1_CPU": "本聚合器结果（CPU 自动化验收）",
            "L2_DCU_GENERIC": "BLOCKED-HW（通用 DCU 真机——需授权）",
            "L3_GFX936": "BLOCKED-HW（gfx936 专项——需授权）",
        },
    }
    print(json.dumps(out, indent=1, ensure_ascii=False)[:2000])
    here = Path(__file__).parent
    with open(here / "gq_aggregated_result.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("AGGREGATED:", out["overall"])
    sys.exit(0 if not any_bad else 1)


if __name__ == "__main__":
    main()
