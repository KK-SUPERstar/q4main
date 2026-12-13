# Copyright (c) 2025 BAAI. All rights reserved.
#
# Register namespaced vLLM op schemas so that vllm compilation passes can
# reference them for pattern matching even when the native vllm._C extension
# is not compiled for this platform.

import logging
import os
from functools import lru_cache

import torch

logger = logging.getLogger(__name__)

# These optional kernels use schema presence as an upstream capability probe.
# They are not needed by compilation pattern imports. Defining only a schema
# would suppress the real Triton/Torch fallback despite having no CUDA kernel.
_OPTIONAL_NATIVE_ONLY_OPS = frozenset(
    {
        "dsv3_fused_a_gemm",
        "fused_gdn_decode_post_conv_mtp",
        "fused_kda_decode",
        "fused_kda_chunk",
        "hadacore_transform",
        "kimi_k3_attn_res",
    }
)


@lru_cache(maxsize=1)
def _log_amd_host_view_once() -> None:
    logger.info(
        "Using the AMD ROCm zero-copy host mapping for "
        "_C::get_cuda_view_from_cpu_tensor."
    )


def _unavailable_cuda_view(tensor):
    raise RuntimeError(
        "vLLM empty builds do not provide a mapped CUDA view of CPU memory; "
        "this backend must provide an implementation or avoid mapped CPU buffers"
    )


def _accelerator_view_from_cpu_tensor(tensor):
    """Dispatch ``_C::get_cuda_view_from_cpu_tensor`` to the vendor's mapping.

    vLLM routes UVA input buffers through this operator, which only the native
    CUDA extension provides. AMD/ROCm honours the same contract with a real
    zero-copy mapping. The vendor is resolved per call rather than at
    registration time, because schema registration can run before the platform
    shim is constructed (and in worker subprocesses that register anew).

    Detection goes through DeviceInfo, which reads the vendor straight from
    FlagGems and is therefore answerable before vLLM's platform object exists;
    ``current_platform`` is only a fallback for callers that replace it.
    """
    vendor = None
    try:
        from vllm_fl.utils import DeviceInfo

        vendor = DeviceInfo().vendor_name
    except Exception:
        try:
            from vllm.platforms import current_platform

            vendor = getattr(current_platform, "vendor_name", None)
        except Exception:
            vendor = None

    if vendor == "amd":
        from vllm_fl.dispatch.backends.vendor.amd.impl.uva import (
            get_cuda_view_from_cpu_tensor_amd,
        )

        _log_amd_host_view_once()
        return get_cuda_view_from_cpu_tensor_amd(tensor)

    return _unavailable_cuda_view(tensor)


def _unavailable_weak_ref(tensor):
    raise RuntimeError(
        "CUDA graph weak references require the vllm_fl._C extension; "
        "install the plugin with VLLM_VENDOR=cuda"
    )


# A capable GPU does not supply the absent CUTLASS kernels. Keep upstream
# selection on implementations that an EMPTY wheel actually provides.
_QUERY_OP_IMPLS = [
    ("cutlass_scaled_mm_supports_fp8", lambda cap: False),
    ("cutlass_scaled_mm_supports_block_fp8", lambda cap: False),
    ("cutlass_group_gemm_supported", lambda cap: False),
    ("cutlass_scaled_mm_supports_fp4", lambda cap: False),
    ("weak_ref_tensor", _unavailable_weak_ref),
]


def _apply_repetition_penalties_impl(
    logits: torch.Tensor,
    prompt_mask: torch.Tensor,
    output_mask: torch.Tensor,
    repetition_penalties: torch.Tensor,
) -> None:
    """Pure-torch fallback for _C::apply_repetition_penalties_."""
    rp = repetition_penalties.unsqueeze(dim=1).repeat(1, logits.size(1))
    penalties = torch.where(prompt_mask | output_mask, rp, 1.0)
    scaling = torch.where(logits > 0, 1.0 / penalties, penalties)
    logits.mul_(scaling)


_TOPK_TRACE_HITS: set[int] = set()


def _top_k_per_row_decode_impl(
    logits: torch.Tensor,
    next_n: int,
    seq_lens: torch.Tensor,
    indices: torch.Tensor,
    numRows: int,
    stride0: int,
    stride1: int,
    topK: int,
) -> None:
    """Pure-torch per-row masked top-k fallback for _C::top_k_per_row_decode.

    For row r, select the topK column indices with the largest logits among
    columns c < seq_lens[r]; write them into indices[r]. Mirrors the
    ROCm/AITER decode indexer kernel semantics (qwen4_exp amd QSA path).
    """
    nrows, ncols = logits.shape[0], logits.shape[1]
    k = min(topK, ncols)
    if k <= 0:
        return
    # Q4_QSA_DECODE_TOPK
    if next_n == 1 and os.environ.get("Q4_QSA_DECODE_TOPK") == "1":
        from vllm.models.qwen4_exp.amd.ops.qsa_topk_amd import qsa_select_blocks

        if qsa_select_blocks(logits, seq_lens, indices, topK):
            return
    row_len = seq_lens.to(torch.long).unsqueeze(1)
    cols = torch.arange(ncols, device=logits.device)
    mask = cols.unsqueeze(0) < row_len
    scores = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    _, topi = scores.topk(k, dim=1)
    indices[:, :k] = topi.to(indices.dtype)
    if os.environ.get("Q4_TOPK_TRACE") == "1":
        _pid = os.getpid()
        if _pid not in _TOPK_TRACE_HITS:
            _TOPK_TRACE_HITS.add(_pid)
            try:
                with open("/tmp/q4_topk_hits.log", "a", encoding="utf-8") as _f:
                    _f.write(
                        "%d shape=%s next_n=%d topK=%d rowlen_max=%d\n"
                        % (
                            _pid,
                            tuple(logits.shape),
                            int(next_n),
                            int(topK),
                            int(row_len.max().item()),
                        )
                    )
            except OSError:
                pass


# Ops that need a CUDA dispatch because vLLM calls them directly
# (not routed through FL's call_op) and only has _C kernel + torch fallback
# gated behind is_cuda checks.
_CUDA_FALLBACK_IMPLS = [
    ("apply_repetition_penalties_", _apply_repetition_penalties_impl),
    ("top_k_per_row_decode", _top_k_per_row_decode_impl),
]


def _is_metax_backend() -> bool:
    """True when vLLM resolved the MetaX (maca) platform.

    On that backend ``mcoplib._C`` already owns ``torch.ops._C``.  Importing
    vLLM's own ``vllm._C`` .so would dlopen a second copy of the same operator
    names and raise a duplicate-registration ``c10::Error``, so every
    ``import vllm._C`` below is gated on this check.
    """
    # Non-reentrant by construction: this function is reached from the
    # ``vllm.platform_plugins`` entry point (vllm_fl:register) while
    # vllm.platforms is still resolving ``current_platform``.  A plain
    # ``from vllm.platforms import current_platform`` here would re-enter that
    # resolution, recursing until RecursionError and leaving vLLM with
    # UnspecifiedPlatform.  Consult only an *already resolved* platform and
    # otherwise fall back to a hardware/environment probe.
    import importlib.util
    import sys

    resolved = getattr(sys.modules.get("vllm.platforms"), "_current_platform", None)
    if resolved is not None:
        # Look the hook up on the class: ``Platform.__getattr__`` logs a
        # "does not have this attribute" warning via ``vllm.distributed``, which
        # is a circular import while the plugin is still registering.
        is_metax = getattr(type(resolved), "is_metax", None)
        if callable(is_metax):
            try:
                return bool(is_metax(resolved))
            except Exception:
                pass
    if os.environ.get("GEMS_VENDOR", "").strip().lower() == "metax":
        return True
    try:
        return importlib.util.find_spec("mcoplib") is not None
    except Exception:
        return False


# 重复注册的确定性信号：命中即视为幂等成功；其余 RuntimeError 一律上抛，
# 禁止用宽泛 except 掩盖真实注册失败（如 schema 缺失、签名不匹配）。
_DUP_REGISTRATION_MARKERS = (
    "with the same name and overload name multiple times",
    "already a kernel registered",
    "already registered for dispatch key",
    "already exists for dispatch key",
    "already an implementation",
    "Duplicate registration",
)


def _schema_present(namespace: str, op_name: str, overload: str = "default") -> bool:
    """该 namespace 下是否已存在该算子该 overload 的 schema。"""
    ops = getattr(torch.ops, namespace, None)
    if ops is None:
        return False
    op = getattr(ops, op_name, None)
    if op is None:
        return False
    return hasattr(op, overload)


def _impl_present(namespace: str, op_name: str, dispatch_key: str) -> bool:
    """该算子在该 Dispatch Key 上是否已有 kernel 实现。

    必须按 Dispatch Key 独立判断：hygon 部署里 vllm_fl._C 只带了
    weak_ref_tensor 等少数算子的 C++ 实现，其余 _C 算子只有 schema。
    schema 存在被当成"实现已存在"，正是 top_k_per_row_decode 缺失实现的
    直接原因。
    """
    probe = getattr(getattr(torch, "_C", None),
                    "_dispatch_has_kernel_for_dispatch_key", None)
    if not callable(probe):
        return False
    return bool(probe("%s::%s" % (namespace, op_name), dispatch_key))


def _any_impl_present(namespace: str, op_name: str) -> bool:
    """该算子是否已有任意 Dispatch Key 的实现（调用前 schema 必须已定义）。

    占位类算子（如 weak_ref_tensor 的"不可用"实现）只应在完全没有任何实现
    时注册；vllm_fl._C 的 C++ 实现可能落在 CompositeExplicitAutograd/CUDA 等
    任意 Key，必须用 any-kernel 判断，不能只查单一 Key。
    """
    probe = getattr(getattr(torch, "_C", None), "_dispatch_has_kernel", None)
    if not callable(probe):
        return False
    return bool(probe("%s::%s" % (namespace, op_name)))


def _is_duplicate_registration_error(exc: RuntimeError) -> bool:
    """仅在错误文本命中确定性重复注册标记时返回 True。"""
    msg = str(exc)
    return any(marker in msg for marker in _DUP_REGISTRATION_MARKERS)


def _define_schema(lib, namespace: str, schema: str, full_name: str) -> str:
    """按算子独立去重地定义 schema，返回注册结果状态。"""
    op_name = full_name.split(".")[0]
    overload = full_name.split(".")[1] if "." in full_name else "default"
    if _schema_present(namespace, op_name, overload):
        return "exists"
    try:
        lib.define(schema)
    except RuntimeError as exc:
        if _is_duplicate_registration_error(exc):
            return "dup_recovered"
        raise RuntimeError(
            f"Failed to register the vLLM 0.32 schema {namespace}::{full_name}"
        ) from exc
    return "defined"


def _register_impl(lib, op_name: str, fn, dispatch_key: str,
                   any_impl: bool = False) -> str:
    """按 Dispatch Key 独立注册实现，返回注册结果状态。

    schema 缺失时不再靠异常吞掉，而是明确记为 skipped_no_schema；
    实现已存在（同 key）则跳过，绝不因 schema 已存在而误判实现已存在。
    """
    if not _schema_present("_C", op_name):
        return "skipped_no_schema"
    if any_impl:
        if _any_impl_present("_C", op_name):
            return "skipped_impl_exists"
    elif _impl_present("_C", op_name, dispatch_key):
        return "skipped_impl_exists"
    try:
        lib.impl(op_name, fn, dispatch_key)
    except RuntimeError as exc:
        if _is_duplicate_registration_error(exc):
            return "dup_recovered"
        raise
    return "registered"


def register_op_schemas() -> dict:
    """注册缺失的 vLLM _C schema 与纯 torch 回退实现，返回逐项结果。

    幂等：第二次调用直接返回首次注册报告，不重复 define / impl。
    """
    if getattr(register_op_schemas, "_libs", None) is not None:
        return getattr(register_op_schemas, "_report", {})

    # MetaX 由 mcoplib._C 独占 _C，必须整体跳过；其余后端（含 hygon/gfx936）
    # 的重复注册由下面逐算子 / 逐 Dispatch Key 去重处理。
    if _is_metax_backend():
        logger.debug(
            "Skipping vllm._C import: _C ops are already provided by the active backend"
        )
        register_op_schemas._libs = {}
        register_op_schemas._report = {"skipped": "metax"}
        return register_op_schemas._report

    native_extension = None
    try:
        import vllm._C  # noqa: F401

        native_extension = "vllm._C"
    except (ImportError, OSError):
        pass

    # Pre-load mcoplib._C (MetaX) so its TORCH_LIBRARY registrations land
    # before our FRAGMENT definitions.
    import importlib.util

    if importlib.util.find_spec("mcoplib") is not None:
        try:
            import mcoplib._C  # noqa: F401
        except ImportError:
            logger.warning("Failed to import mcoplib._C")

    # FlagOS/Hygon：先把 vllm_fl._C 拉起来，让其 C++ TORCH_LIBRARY 注册早于本模块的
    # FRAGMENT 定义，避免 `_C::weak_ref_tensor` 重复注册导致 abort。
    # 只有原生 vllm._C 缺失时才预加载 vllm_fl._C：两者同时加载会重复注册同名
    # C++ TORCH_LIBRARY（真机实测 rc=134 Duplicate registration）。
    if native_extension is None:
        try:
            import vllm_fl._C  # noqa: F401
        except Exception as _e:  # 仅记录加载失败；后续 define 仍兜底 schema
            logger.debug("vllm_fl._C preload failed: %s", _e)

    from vllm_fl.ops._C_ops_schemas import SCHEMAS as schemas

    if not schemas:
        logger.warning("No op schemas found; torch.compile may not work.")
        register_op_schemas._libs = {}
        register_op_schemas._report = {"skipped": "no_schemas"}
        return register_op_schemas._report

    libs = {}
    report = {
        "native_extension": native_extension,
        "schema": {},
        "impl": {},
    }

    for namespace, schema in schemas:
        full_name = schema.split("(")[0]
        op_name = full_name.split(".")[0]
        if namespace == "_C" and op_name in _OPTIONAL_NATIVE_ONLY_OPS:
            continue
        if namespace not in libs:
            libs[namespace] = torch.library.Library(namespace, "FRAGMENT")
        report["schema"][full_name] = _define_schema(
            libs[namespace], namespace, schema, full_name
        )

    c_lib = libs.get("_C")
    if c_lib is not None:
        for name, fn in _QUERY_OP_IMPLS:
            report["impl"][name] = _register_impl(
                c_lib, name, fn, "CompositeImplicitAutograd", any_impl=True
            )

        # The accelerator view takes a *pinned CPU* tensor, so it dispatches on
        # the CPU key rather than CompositeImplicitAutograd.
        report["impl"]["get_cuda_view_from_cpu_tensor"] = _register_impl(
            c_lib, "get_cuda_view_from_cpu_tensor",
            _accelerator_view_from_cpu_tensor, "CPU",
        )

        for name, fn in _CUDA_FALLBACK_IMPLS:
            report["impl"][name] = _register_impl(c_lib, name, fn, "CUDA")

    register_op_schemas._libs = libs
    register_op_schemas._report = report
    return report
