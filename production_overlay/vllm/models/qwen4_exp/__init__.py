# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp model package."""

from typing import TYPE_CHECKING, Any

from .common.hyperconnection import (
    GatedResidual,
    GroupedGemmaRMSNorm,
    HyperConnectionBase,
    HyperConnectionConfig,
)

if TYPE_CHECKING:
    from .amd.model import (
        Qwen4ExpForCausalLM,
        Qwen4ExpForConditionalGeneration,
    )
    from .amd.mtp import Qwen4ExpMTP


def __getattr__(name: str) -> Any:
    if name in {
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpMTP",
    }:
        from vllm.platforms import current_platform

        if current_platform.is_xpu() or current_platform.is_tpu():
            raise NotImplementedError(
                "Qwen4Exp currently supports gfx936/Hygon and ROCm only")
        # 本仓库为 gfx936/BW1000 专用部署：Hygon DTK(PlatformFL,
        # vendor_name=hygon) 与 ROCm/HIP 同源，统一走 amd 自研接线分支；
        # 不再保留 NVIDIA 兼容后端分支（common/ 公共接口除外）。
        _vendor = getattr(current_platform, "vendor_name", "")
        if current_platform.is_rocm() or _vendor == "hygon":
            from .amd.model import (
                Qwen4ExpForCausalLM,
                Qwen4ExpForConditionalGeneration,
            )
            from .amd.mtp import Qwen4ExpMTP
        else:
            raise NotImplementedError(
                "q4main 部署仅支持 gfx936/Hygon 与 ROCm；"
                f"当前平台 vendor={_vendor!r} "
                f"type={getattr(current_platform, 'device_type', None)!r}")

        return {
            "Qwen4ExpForCausalLM": Qwen4ExpForCausalLM,
            "Qwen4ExpForConditionalGeneration": (Qwen4ExpForConditionalGeneration),
            "Qwen4ExpMTP": Qwen4ExpMTP,
        }[name]
    raise AttributeError(name)


__all__ = [
    "GatedResidual",
    "GroupedGemmaRMSNorm",
    "HyperConnectionBase",
    "HyperConnectionConfig",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpMTP",
]
