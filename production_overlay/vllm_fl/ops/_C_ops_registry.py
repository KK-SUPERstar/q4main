# Copyright (c) 2025 BAAI. All rights reserved.
#
# Register namespaced vLLM op schemas so that vllm compilation passes can
# reference them for pattern matching even when the native vllm._C extension
# is not compiled for this platform.

import logging
import os
from contextlib import suppress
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
    row_len = seq_lens.to(torch.long).unsqueeze(1)
    cols = torch.arange(ncols, device=logits.device)
    mask = cols.unsqueeze(0) < row_len
    scores = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    _, topi = scores.topk(k, dim=1)
    indices[:, :k] = topi.to(indices.dtype)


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


def _C_ops_present() -> bool:
    """True when torch.ops._C already carries ops this module would define."""
    ops = getattr(torch.ops, "_C", None)
    if ops is None:
        return False
    names = [name for name, _ in _QUERY_OP_IMPLS]
    names += [name for name, _ in _CUDA_FALLBACK_IMPLS]
    return any(hasattr(ops, name) for name in names)


def register_op_schemas():
    """Register missing vLLM schemas in their upstream namespaces."""
    if getattr(register_op_schemas, "_libs", None) is not None:
        return

    # Bail out before touching vllm._C when the active backend already owns _C.
    if _is_metax_backend() or _C_ops_present():
        logger.debug(
            "Skipping vllm._C import: _C ops are already provided by the active backend"
        )
        return

    try:
        import vllm._C  # noqa: F401

        return
    except (ImportError, OSError):
        pass

    # Pre-load mcoplib._C (MetaX) so its TORCH_LIBRARY registrations land
    # before our FRAGMENT definitions.  The hasattr check below will then
    # skip any ops already registered by mcoplib, avoiding c10::Error.
    import importlib.util

    if importlib.util.find_spec("mcoplib") is not None:
        try:
            import mcoplib._C  # noqa: F401
        except ImportError:
            logger.warning("Failed to import mcoplib._C")

    # FlagOS/Hygon：先把 vllm_fl._C 拉起来，让其 C++ TORCH_LIBRARY 注册早于本模块的
    # FRAGMENT 定义。否则 `_C::weak_ref_tensor` 被注册两次，torch.library 直接 abort
    # （真机实测 rc=134: Duplicate registration ... torch_bindings.cpp:18）。
    try:
        import vllm_fl._C  # noqa: F401
    except Exception as _e:  # 加载失败时保持原行为（后续 define 仍可兜底 schema）
        logger.debug("vllm_fl._C preload failed: %s", _e)
    if _C_ops_present():
        logger.info("Skip schema registration: vllm_fl._C already provides _C ops")
        register_op_schemas._libs = {}
        return

    from vllm_fl.ops._C_ops_schemas import SCHEMAS as schemas

    if not schemas:
        logger.warning("No op schemas found; torch.compile may not work.")
        return

    libs = {}

    for namespace, schema in schemas:
        full_name = schema.split("(")[0]
        op_name = full_name.split(".")[0]
        if namespace == "_C" and op_name in _OPTIONAL_NATIVE_ONLY_OPS:
            continue
        if namespace not in libs:
            libs[namespace] = torch.library.Library(namespace, "FRAGMENT")
        lib = libs[namespace]
        ops = getattr(torch.ops, namespace)
        overload = full_name.split(".")[1] if "." in full_name else "default"
        if hasattr(ops, op_name) and hasattr(getattr(ops, op_name), overload):
            continue
        try:
            lib.define(schema)
        except Exception as e:
            raise RuntimeError(
                f"Failed to register the vLLM 0.32 schema {namespace}::{full_name}"
            ) from e

    c_lib = libs.get("_C")
    if c_lib is not None:
        for name, fn in _QUERY_OP_IMPLS:
            with suppress(RuntimeError):
                c_lib.impl(name, fn, "CompositeImplicitAutograd")

        # The accelerator view takes a *pinned CPU* tensor, so it dispatches on
        # the CPU key rather than CompositeImplicitAutograd. Resolved here, not
        # call time, so it works regardless of registration order.
        with suppress(RuntimeError):
            c_lib.impl(
                "get_cuda_view_from_cpu_tensor",
                _accelerator_view_from_cpu_tensor,
                "CPU",
            )

        for name, fn in _CUDA_FALLBACK_IMPLS:
            with suppress(RuntimeError):
                c_lib.impl(name, fn, "CUDA")

    # Library registrations are removed when the Library is garbage-collected.
    register_op_schemas._libs = libs
