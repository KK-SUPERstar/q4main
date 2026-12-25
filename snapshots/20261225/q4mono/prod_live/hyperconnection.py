# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HyperConnection (Gated Residual) utilities for the AMD model variant.

Implements the HyperConnection residual scheme proposed in
"HyperConnections" (https://arxiv.org/abs/2409.19606). This AMD variant
delays each HC combine to the following HC mix boundary. HC glue kernels,
including fused combine+RMSNorm, live in ``ops/hc.py``; projections remain
standard vLLM Linear modules.

Hidden states between layers have shape ``[..., HC*HS]`` with HS inner
(HC outer, HS inner — checkpoint-native layout).

Typical usage inside a transformer decoder layer::

    self.attn_hc = GatedResidual(hc_config)

    hidden_states, block_input, injection = self.attn_hc.mix(hidden_states)
    attention_output = attention(block_input)
    hidden_states, block_input, injection = self.mlp_hc.combine_and_mix(
        hidden_states, attention_output, injection
    )
"""

import json
import os
import tempfile
import time

import torch
from torch import nn

from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.models.utils import maybe_prefix

from ..common.hyperconnection import (
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from .ops.hc import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
)
from .ops.hc_guard import (
    FUSED as _HC_FUSED,
    REF as _HC_REF,
    REJECT as _HC_REJECT,
    gate_mix_plan as _hc_gate_mix_plan,
)

try:
    from .ops.hc_fused import hc_decode_fused, hc_up_gate_mix_fast, hc_up_gate_mix_silu_fast
    _HC_IMPORT_ERR = None
except Exception as _e:  # 加载失败时禁用融合路径，并记录真实原因（禁静默）
    hc_decode_fused = None
    hc_up_gate_mix_fast = None
    hc_up_gate_mix_silu_fast = None
    _HC_IMPORT_ERR = "%s: %s" % (type(_e).__name__, _e)

_HC_TRACE_ENABLED = os.environ.get("Q4_HC_TRACE", "0") == "1"
_HC_TRACE_NEXT_FLUSH = 0.0
_HC_TRACE = {
    "calls": 0,
    "fused_ok": 0,
    "fused_none": 0,
    "module_none": 0,
    "unsupported_shape": 0,
    "gate_mix_ref": 0,
    "gate_mix_reject": 0,
}


def _hc_gate_mix_ref(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
    """PyTorch 参考实现（数学等价，供形状不满足 kernel 前提时回退）。

    block_input[n, j] = (1/HC) * Σ_s σ(gate[n, s*HC_DIM+j]) * x[n, s*HC_DIM+j]

    x 列宽为 HC_DIM 时按 HC 份复制（对应 model.forward 的
    ``hidden_states.repeat(1, hc_count)`` 语义）；为 HC*HC_DIM 时直接使用。
    """
    n, dim = gate.shape
    hc_dim = dim // hc_count
    xc = x.contiguous()
    if xc.shape[1] == hc_dim:
        xc = xc.repeat(1, hc_count)
    g = gate.to(torch.float32).view(n, hc_count, hc_dim)
    xx = xc.to(torch.float32).view(n, hc_count, hc_dim)
    out = (torch.sigmoid(g) * xx).mean(dim=1)
    return out.to(gate.dtype)


def _hc_gate_mix_guarded(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
    """形状守卫：只有完全满足 kernel 前提才启动融合核，否则 PyTorch 回退。

    r8 VMFault 的直接原因是 ``[M, HC_DIM]`` 的 x 被当作 ``[M, HC*HC_DIM]``
    送入 ``_hc_gate_mix_kernel``，索引越过行尾。此处按 stride/列宽显式判定，
    禁止"看起来能跑"就把窄张量交给 kernel。
    """
    plan = _hc_gate_mix_plan(
        (x.shape[0], x.shape[1]) if x.dim() == 2 else (0,),
        int(x.stride(1)) if x.dim() == 2 else 0,
        (gate.shape[0], gate.shape[1]) if gate.dim() == 2 else (0,),
        int(gate.stride(1)) if gate.dim() == 2 else 0,
        hc_count,
    )
    if plan == _HC_FUSED:
        return hc_gate_mix(x, gate, hc_count)
    if plan == _HC_REF:
        _HC_TRACE["gate_mix_ref"] += 1
        return _hc_gate_mix_ref(x, gate, hc_count)
    _HC_TRACE["gate_mix_reject"] += 1
    raise RuntimeError(
        "hc_gate_mix 不支持 x=%s gate=%s hc=%d"
        % (tuple(x.shape), tuple(gate.shape), hc_count)
    )


def _hc_trace_flush():
    """Publish diagnostic counters locally at most once per second."""
    global _HC_TRACE_NEXT_FLUSH
    if not _HC_TRACE_ENABLED or torch.compiler.is_compiling():
        return
    now = time.monotonic()
    if now < _HC_TRACE_NEXT_FLUSH:
        return
    _HC_TRACE_NEXT_FLUSH = now + 1.0
    tmp_path = None
    try:
        if torch.cuda.is_current_stream_capturing():
            return
        path = f"/tmp/q4_hc_trace_{os.getpid()}.json"
        record = dict(_HC_TRACE, status=hc_status())
        with tempfile.NamedTemporaryFile(
            mode="w", dir="/tmp", prefix=".q4_hc_trace_", encoding="utf-8", delete=False
        ) as stream:
            tmp_path = stream.name
            json.dump(record, stream, ensure_ascii=False, default=str)
        os.replace(tmp_path, path)
        tmp_path = None
    except (OSError, RuntimeError):
        # Diagnostics must not interrupt a model forward.
        pass
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

def hc_status():
    import os as _os
    try:
        from .ops import _libresolve as _lr
        lib_state = _lr.native_lib_resolution()
    except Exception as _e:
        lib_state = {"error": "%s: %s" % (type(_e).__name__, _e)}
    return {
        "fused_fn_available": hc_decode_fused is not None,
        "import_error": _HC_IMPORT_ERR,
        "env_Q4_HC_FUSED": _os.environ.get("Q4_HC_FUSED", "1"),
        "trace": dict(_HC_TRACE),
        "lib_state": lib_state,
    }


# ---------------------------------------------------------------------------
# Gated-residual variant
# ---------------------------------------------------------------------------
class GatedResidual(nn.Module):
    """Gated HyperConnection with learnable low-rank mixing and injection.

    ``combine_and_mix()`` runs the pre pipeline (grouped GemmaRMSNorm -> merged
    low-rank down+inject GEMM -> silu -> up GEMM -> sigmoid -> gated mean
    over the HC streams). When passed a pending block output and an injection,
    it fuses their residual combine with the RMSNorm. Final mixers use
    ``use_combine=False`` and do not produce a new injection.

    Weights: the norm owns the grouped GemmaRMSNorm affine; the projections
    are vLLM Linear modules (merged replicated linear for down+inject), so
    GEMM dispatch (e.g. the low-latency skinny GEMM) applies through the
    standard quant_method mechanism.
    """

    def __init__(
        self,
        config: HyperConnectionConfig,
        use_combine: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.lora_rank = config.hc_lowrank
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.use_combine = use_combine
        # Candidate requires explicit opt-in until real model GPU parity and
        # throughput pass. Decide before down to avoid discarded work.
        self._hc_supported = (
            os.environ.get("Q4_HC_HIP_CANDIDATE") == "1"
            and self.hc_count == 4 and self.hidden_size == 2048
            and self.lora_rank == 256
        )

        norm_size = (
            self.hyper_hidden_size if config.hc_per_branch_norm else config.hidden_size
        )
        group_size = config.hidden_size if config.hc_per_branch_norm else None
        # Normalize each H-sized HC stream independently while retaining a
        # separate affine weight for every element of the HC*H layout.
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_size,
            eps=config.rms_norm_eps,
            group_size=group_size,
            dtype=config.params_dtype,
        )

        # -- vLLM Linear weights --------------------------------------------
        # The merged skinny-GEMM shape is physically padded to 16 rows for
        # alignment and efficient backend dispatch.
        self.pad_size = (-(self.lora_rank + self.hc_count)) % 16 if use_combine else 0
        if use_combine:
            self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(
                self.hyper_hidden_size,
                [self.lora_rank, self.hc_count]
                + ([self.pad_size] if self.pad_size else []),
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down_block_inject"),
                return_bias=False,
                disable_tp=True,
            )
        else:
            self.input_mix_weight_down = ReplicatedLinear(
                self.hyper_hidden_size,
                self.lora_rank,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down"),
                return_bias=False,
            )
        self.input_mix_weight_up = ReplicatedLinear(
            self.lora_rank,
            self.hyper_hidden_size,
            bias=False,
            params_dtype=config.params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "input_mix_weight_up"),
            return_bias=False,
        )

    def mix(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        xn = grouped_gemma_rmsnorm(
            hidden_states,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        if _HC_TRACE_ENABLED:
            _HC_TRACE["calls"] += 1
        if self._hc_supported and hc_decode_fused is not None:
            fused = hc_decode_fused(
                xn,
                (self.input_mix_weight_down_block_inject.weight
                 if self.use_combine else self.input_mix_weight_down.weight),
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.lora_rank,
                self.use_combine,
            )
            if fused is not None:
                if _HC_TRACE_ENABLED:
                    _HC_TRACE["fused_ok"] += 1
                block_input, injection = fused
                _hc_trace_flush()
                return hidden_states, block_input, injection
            if _HC_TRACE_ENABLED:
                _HC_TRACE["fused_none"] += 1
        elif _HC_TRACE_ENABLED:
            _HC_TRACE["module_none" if self._hc_supported else "unsupported_shape"] += 1

        if self.use_combine:
            # produce injection logits for combine
            split_sizes = [self.lora_rank, self.hc_count, self.pad_size]
            down_and_injection = self.input_mix_weight_down_block_inject(xn)
            lora, injection, _ = down_and_injection.split(split_sizes, dim=-1)
        else:
            lora = self.input_mix_weight_down(xn)
            injection = None

        block_input = None
        # Fast fused path: hc_silu(bf16 semantics) + up + sigmoid + gate_mix.
        if hc_up_gate_mix_silu_fast is not None:
            block_input = hc_up_gate_mix_silu_fast(
                lora, self.input_mix_weight_up.weight, xn, self.hc_count)
        if block_input is None:
            lora = hc_silu(lora, self.hc_count)
            if hc_up_gate_mix_fast is not None:
                block_input = hc_up_gate_mix_fast(
                    lora, self.input_mix_weight_up.weight, xn, self.hc_count)
        if block_input is None:
            gate = self.input_mix_weight_up(lora)  # [M, D]
            block_input = _hc_gate_mix_guarded(xn, gate, self.hc_count)

        _hc_trace_flush()
        return hidden_states, block_input, injection

    def combine_and_mix(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Consume a pending combine, then prepare the next block input.

        ``hidden_states`` is the multi-stream state from before the pending
        block's mix. Its combine with ``block_output`` is fused with this
        module's input RMSNorm.
        """
        hidden_states, xn = hc_combine_norm(
            hidden_states,
            prev_block_output,
            prev_injection,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        if self._hc_supported and hc_decode_fused is not None:
            fused = hc_decode_fused(
                xn,
                (self.input_mix_weight_down_block_inject.weight
                 if self.use_combine else self.input_mix_weight_down.weight),
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.lora_rank,
                self.use_combine,
            )
            if fused is not None:
                block_input, injection = fused
                return hidden_states, block_input, injection

        if self.use_combine:
            # produce injection logits for combine
            split_sizes = [self.lora_rank, self.hc_count, self.pad_size]
            down_and_injection = self.input_mix_weight_down_block_inject(xn)
            lora, injection, _ = down_and_injection.split(split_sizes, dim=-1)
        else:
            lora = self.input_mix_weight_down(xn)
            injection = None

        block_input = None
        # Fast fused path: hc_silu(bf16 semantics) + up + sigmoid + gate_mix.
        if hc_up_gate_mix_silu_fast is not None:
            block_input = hc_up_gate_mix_silu_fast(
                lora, self.input_mix_weight_up.weight, xn, self.hc_count)
        if block_input is None:
            lora = hc_silu(lora, self.hc_count)
            if hc_up_gate_mix_fast is not None:
                block_input = hc_up_gate_mix_fast(
                    lora, self.input_mix_weight_up.weight, xn, self.hc_count)
        if block_input is None:
            gate = self.input_mix_weight_up(lora)  # [M, D]
            block_input = _hc_gate_mix_guarded(xn, gate, self.hc_count)

        _hc_trace_flush()
        return hidden_states, block_input, injection

    def combine(
        self,
        hidden_states: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
    ) -> torch.Tensor:
        return hc_combine(hidden_states, block_output, injection, self.hc_count)

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size


__all__ = [
    "GatedResidual",
    "GroupedGemmaRMSNorm",
    "HyperConnectionConfig",
]
