"""_C_ops_registry schema / implementation 注册逻辑回归（纯 CPU，无 torch 依赖）。

覆盖本轮五条要求：
  1. Schema 按算子（含 overload）独立去重；
  2. Implementation 按 Dispatch Key 独立判断——schema 已存在不等于实现存在；
  3. 非重复注册类 RuntimeError 必须上抛，不允许宽泛吞掉；
  4. weak_ref_tensor 已存在（schema+impl）时，top_k_per_row_decode 仍完成注册；
  5. 连续注册两次正常（入口幂等 + 逐项去重）。

用最小 fake torch 复刻 torch.ops / torch.library.Library /
_dispatch_has_kernel_for_dispatch_key 的真实语义，直接执行注册编排代码。
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REGISTRY = os.path.join(
    REPO, "production_overlay/vllm_fl/ops/_C_ops_registry.py"
)

SCHEMAS = [
    ("_C", "cutlass_scaled_mm_supports_fp8(int cuda_device_capability) -> bool"),
    ("_C", "cutlass_scaled_mm_supports_block_fp8(int cuda_device_capability) -> bool"),
    ("_C", "cutlass_group_gemm_supported(int cuda_device_capability) -> bool"),
    ("_C", "cutlass_scaled_mm_supports_fp4(int cuda_device_capability) -> bool"),
    ("_C", "weak_ref_tensor(Tensor input) -> Tensor"),
    (
        "_C",
        "apply_repetition_penalties_(Tensor! logits, Tensor prompt_mask, "
        "Tensor output_mask, Tensor repetition_penalties) -> ()",
    ),
    (
        "_C",
        "top_k_per_row_decode(Tensor logits, int next_n, Tensor seq_lens, "
        "Tensor! indices, int numRows, int stride0, int stride1, int topK) -> ()",
    ),
    ("_C", "get_cuda_view_from_cpu_tensor(Tensor input) -> Tensor"),
]


class _FakeRegistry:
    def __init__(self):
        self.schemas = set()  # (ns, op, overload)
        self.impls = {}  # (ns, op, dispatch_key) -> fn
        self.ns_objs = {}

    def ensure_op(self, ns, op):
        ns_obj = self.ns_objs.setdefault(ns, _OpsNamespace(ns, self))
        ns_obj.ops.setdefault(op, _Op(ns, op, self))
        return ns_obj.ops[op]


class _Op:
    def __init__(self, ns, name, reg):
        self._ns = ns
        self._name = name
        self._reg = reg

    def __getattr__(self, overload):
        if (self._ns, self._name, overload) in self._reg.schemas:
            return object()
        raise AttributeError(overload)


class _OpsNamespace:
    def __init__(self, ns, reg):
        self._ns = ns
        self._reg = reg
        self.ops = {}

    def __getattr__(self, name):
        if name in self.ops:
            return self.ops[name]
        raise AttributeError(name)


class _FakeOps:
    def __init__(self, reg):
        self._reg = reg

    def __getattr__(self, ns):
        if ns in self._reg.ns_objs:
            return self._reg.ns_objs[ns]
        raise AttributeError(ns)


class _FakeLibrary:
    def __init__(self, ns, kind, reg):
        self._ns = ns
        self._kind = kind
        self._reg = reg

    def define(self, schema):
        full = schema.split("(")[0]
        op = full.split(".")[0]
        overload = full.split(".")[1] if "." in full else "default"
        if (self._ns, op, overload) in self._reg.schemas:
            raise RuntimeError(
                "already a kernel registered for %s::%s" % (self._ns, op)
            )
        self._reg.ensure_op(self._ns, op)
        self._reg.schemas.add((self._ns, op, overload))

    def impl(self, name, fn, dispatch_key):
        key = (self._ns, name, dispatch_key)
        if not any(s[0] == self._ns and s[1] == name for s in self._reg.schemas):
            raise RuntimeError(
                "operator %s::%s does not exist" % (self._ns, name)
            )
        if key in self._reg.impls:
            raise RuntimeError(
                "already a kernel registered for %s::%s, dispatch key %s"
                % (self._ns, name, dispatch_key)
            )
        self._reg.impls[key] = fn


def _install_env(monkeypatch):
    reg = _FakeRegistry()

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = object
    fake_torch.ops = _FakeOps(reg)
    fake_torch.library = types.SimpleNamespace(
        Library=lambda ns, kind: _FakeLibrary(ns, kind, reg)
    )

    def _has_kernel(qname, dispatch_key):
        ns, name = qname.split("::")
        return (ns, name, dispatch_key) in reg.impls

    def _has_any_kernel(qname):
        ns, name = qname.split("::")
        return any(k[0] == ns and k[1] == name for k in reg.impls)

    fake_torch._C = types.SimpleNamespace(
        _dispatch_has_kernel_for_dispatch_key=_has_kernel,
        _dispatch_has_kernel=_has_any_kernel,
    )

    for name in ("vllm", "vllm_fl", "vllm_fl.ops", "vllm_fl.ops._C_ops_schemas"):
        mod = types.ModuleType(name)
        mod.__path__ = []
        monkeypatch.setitem(sys.modules, name, mod)
    sys.modules["vllm_fl.ops._C_ops_schemas"].SCHEMAS = list(SCHEMAS)
    sys.modules["vllm_fl._C"] = types.ModuleType("vllm_fl._C")

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    # vllm._C 在本部署不存在：置 None 使 import 抛 ImportError。
    monkeypatch.setitem(sys.modules, "vllm._C", None)
    monkeypatch.delenv("GEMS_VENDOR", raising=False)

    spec = importlib.util.spec_from_file_location("q4_registry_under_test", REGISTRY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, reg


def _reset(mod):
    mod.register_op_schemas._libs = None
    if hasattr(mod.register_op_schemas, "_report"):
        del mod.register_op_schemas._report


def test_schema_dedup_per_op(monkeypatch):
    """1) 已存在 schema 的算子跳过 define，其余独立定义。"""
    mod, reg = _install_env(monkeypatch)
    reg.ensure_op("_C", "weak_ref_tensor")
    reg.schemas.add(("_C", "weak_ref_tensor", "default"))

    report = mod.register_op_schemas()
    assert report["schema"]["weak_ref_tensor"] == "exists"
    assert report["schema"]["top_k_per_row_decode"] == "defined"
    assert report["schema"]["apply_repetition_penalties_"] == "defined"


def test_impl_registered_when_schema_present_but_no_kernel(monkeypatch):
    """2)+4) weak_ref_tensor 有 schema+impl（任意 Key）时，topk 仍注册实现。"""
    mod, reg = _install_env(monkeypatch)
    reg.ensure_op("_C", "weak_ref_tensor")
    reg.schemas.add(("_C", "weak_ref_tensor", "default"))
    sentinel = object()
    # 真实 vllm_fl._C 的 C++ 实现常落在 CompositeExplicitAutograd 而非 Implicit
    reg.impls[("_C", "weak_ref_tensor", "CompositeExplicitAutograd")] = sentinel

    report = mod.register_op_schemas()

    assert report["impl"]["weak_ref_tensor"] == "skipped_impl_exists"
    assert reg.impls[("_C", "weak_ref_tensor", "CompositeExplicitAutograd")] is sentinel
    assert not any(
        k == ("_C", "weak_ref_tensor", "CompositeImplicitAutograd")
        for k in reg.impls
    ), "占位实现不得覆盖已存在的真实实现"
    assert report["impl"]["top_k_per_row_decode"] == "registered"
    assert ("_C", "top_k_per_row_decode", "CUDA") in reg.impls
    assert report["impl"]["apply_repetition_penalties_"] == "registered"
    assert ("_C", "apply_repetition_penalties_", "CUDA") in reg.impls


def test_query_impls_registered_per_dispatch_key(monkeypatch):
    """2) 查询类实现走 CompositeImplicitAutograd，accel view 走 CPU。"""
    mod, reg = _install_env(monkeypatch)
    report = mod.register_op_schemas()
    for name in (
        "cutlass_scaled_mm_supports_fp8",
        "cutlass_scaled_mm_supports_block_fp8",
        "cutlass_group_gemm_supported",
        "cutlass_scaled_mm_supports_fp4",
    ):
        assert report["impl"][name] == "registered"
        assert ("_C", name, "CompositeImplicitAutograd") in reg.impls
    assert report["impl"]["get_cuda_view_from_cpu_tensor"] == "registered"
    assert ("_C", "get_cuda_view_from_cpu_tensor", "CPU") in reg.impls


def test_non_duplicate_runtimeerror_propagates(monkeypatch):
    """3) 非重复注册类 RuntimeError 必须上抛，不得被吞。"""
    mod, reg = _install_env(monkeypatch)
    reg.ensure_op("_C", "top_k_per_row_decode")
    reg.schemas.add(("_C", "top_k_per_row_decode", "default"))

    class _Boom:
        def impl(self, name, fn, key):
            raise RuntimeError("schema signature mismatch: unexpected kwarg")

    with pytest.raises(RuntimeError, match="signature mismatch"):
        mod._register_impl(_Boom(), "top_k_per_row_decode", object(), "CUDA")


def test_missing_schema_is_reported_not_swallowed(monkeypatch):
    """3) schema 缺失时返回显式状态，而不是靠异常吞掉。"""
    mod, reg = _install_env(monkeypatch)
    assert mod._register_impl(object(), "no_such_op", object(), "CUDA") == (
        "skipped_no_schema"
    )


def test_idempotent_repeated_registration(monkeypatch):
    """5) 连续注册两次正常：第二次全量去重，实现数量不增。"""
    mod, reg = _install_env(monkeypatch)
    first = mod.register_op_schemas()
    impl_count = len(reg.impls)

    # 同一进程内重复调用：直接返回首次报告
    assert mod.register_op_schemas() == first

    # 模拟重新进入注册（新进程语义）：清空入口缓存后再跑一遍
    _reset(mod)
    second = mod.register_op_schemas()

    assert len(reg.impls) == impl_count
    assert second["impl"]["top_k_per_row_decode"] == "skipped_impl_exists"
    assert second["schema"]["top_k_per_row_decode"] == "exists"
    assert all(v in ("exists", "dup_recovered") for v in second["schema"].values())
