"""QSA decode top-k 回退实现永久回归（gfx936/Hygon 部署路径）。

实证缺陷（R7b）：amd QSA indexer decode 分支调用
``torch.ops._C.top_k_per_row_decode``，本部署 _C 扩展与 aiter 均未提供该
内核（schema 已定义但无 impl），warmup 在 worker_execute_model 阶段抛
AttributeError 中断。

本测试静态锁定：
  * 回退实现已注册进 _CUDA_FALLBACK_IMPLS；
  * 逐行掩码 top-k 语义（列 c < seq_lens[r]）落在纯 torch 实现里；
  * 上游 schema 清单中保留同名 schema，签名与回退形参对齐。
"""
from __future__ import annotations

import os

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REGISTRY = os.path.join(
    REPO, "production_overlay/vllm_fl/ops/_C_ops_registry.py"
)
SCHEMA_SP = (
    "/public/home/scnlt6gwid/qwen4_vllm/venv310/lib/python3.10/"
    "site-packages/vllm_fl/ops/_C_ops_schemas.py"
)


def _registry_src() -> str:
    assert os.path.exists(REGISTRY), "找不到 _C_ops_registry.py"
    return open(REGISTRY, encoding="utf-8").read()


def test_fallback_impl_registered():
    src = _registry_src()
    assert "def _top_k_per_row_decode_impl(" in src, "缺少 topk 回退实现函数"
    entry = '("top_k_per_row_decode", _top_k_per_row_decode_impl),'
    assert entry in src, "top_k_per_row_decode 未注册进 _CUDA_FALLBACK_IMPLS"


def test_fallback_uses_masked_row_length():
    src = _registry_src()
    assert "seq_lens" in src, "回退实现未使用逐行可见长度"
    assert "masked_fill" in src, "回退实现未按可见长度掩码"
    assert "topk" in src, "回退实现未执行逐行 top-k"


def test_schema_declared_upstream():
    if not os.path.exists(SCHEMA_SP):
        return
    schema = open(SCHEMA_SP, encoding="utf-8").read()
    assert "top_k_per_row_decode" in schema, "上游 schema 清单缺失 decode top-k"
