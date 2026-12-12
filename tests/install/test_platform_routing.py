"""平台路由永久回归（gfx936/Hygon 部署路径）。

实证缺陷（R7）：PlatformFL vendor_name=hygon、is_rocm=False，旧 __init__
只认 is_rocm()，导致模型被误路由到 `.nvidia.model`，amd 自研接线
（boot check / MoE / HC / GDN）整条未进入生产 forward。

本测试静态锁定路由约定：
  * hygon 与 ROCm 均解析到 `.amd.model`；
  * 本部署路径不再保留 `.nvidia` 后端分支；
  * `common/` 公共接口（GatedResidual 等）保留。
"""
from __future__ import annotations

import os

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CANDIDATES = [
    os.path.join(REPO, "production_overlay/vllm/models/qwen4_exp/__init__.py"),
    "/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/"
    "vllm/models/qwen4_exp/__init__.py",
]


def _load():
    path = next((p for p in CANDIDATES if os.path.exists(p)), None)
    assert path, "找不到 qwen4_exp/__init__.py"
    return path, open(path, encoding="utf-8").read()


def test_hygon_routes_to_amd_branch():
    _, src = _load()
    assert "_vendor == \"hygon\"" in src, "hygon 未纳入 amd 路由条件"
    assert "from .amd.model import" in src, "amd.model 未被路由引用"
    assert "from .amd.mtp import" in src, "amd.mtp 未被路由引用"


def test_nvidia_branch_removed_from_deployment():
    _, src = _load()
    assert ".nvidia.model" not in src, "部署路径仍残留 nvidia.model 后端"
    assert ".nvidia.mtp" not in src, "部署路径仍残留 nvidia.mtp 后端"


def test_common_interfaces_preserved():
    _, src = _load()
    assert "from .common.hyperconnection import" in src
    for name in ("GatedResidual", "GroupedGemmaRMSNorm",
                 "HyperConnectionBase", "HyperConnectionConfig"):
        assert name in src, f"公共接口 {name} 缺失"
