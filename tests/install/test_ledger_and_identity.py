import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _run(*args):
    return subprocess.run([sys.executable, *args], cwd=REPO, capture_output=True, text=True)


def test_ledger_has_30_unique_items():
    r = _run("tools/audit/ledger_count.py", "docs/RECTIFICATION_LEDGER.md")
    assert r.returncode == 0, r.stderr
    data = json.loads(r.stdout)
    assert data["items"] == 30
    assert data["missing"] == []
    assert sum(data["counts"].values()) == 30


def test_install_identity_tool_detects_drift(tmp_path):
    """工具必须能把漂移判为失败，而不是永远 OK。"""
    import shutil
    sp = tmp_path / "sp"
    repo = tmp_path / "repo"
    src = REPO / "production_overlay/vllm/models/qwen4_exp/amd/ops/_libresolve.py"
    inst = sp / "vllm/models/qwen4_exp/amd/ops/_libresolve.py"
    inst.parent.mkdir(parents=True)
    shutil.copy(src, inst)
    # 无 git 仓库 → 全部 NOT_IN_HEAD → 必须非 0
    r = _run("tools/audit/install_identity.py", "--repo", str(REPO),
             "--installed", str(sp), "--json")
    data = json.loads(r.stdout)
    assert r.returncode == 2
    assert data["drift"] >= 1
