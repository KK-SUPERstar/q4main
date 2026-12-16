# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import os
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

import vllm.envs as envs
from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    LogprobsTensors,
    ModelRunnerOutput,
    PoolerOutput,
)
from vllm.v1.worker.gpu.sample.output import SamplerOutput, SamplingMaskTensors
from vllm.v1.worker.utils import raise_if_nan_logits

if TYPE_CHECKING:
    from vllm.distributed.aux_output_connector.worker import PendingAuxOutput
    from vllm.v1.worker.gpu.input_batch import InputBatch


@dataclass(frozen=True)
class StepTimingSample:
    forward_ms: float
    drafter_ms: float
    num_target_tokens: int
    num_reqs: int
    full_cudagraph: bool


def _timing_event() -> torch.cuda.Event:
    return torch.cuda.Event(enable_timing=True)


@dataclass
class StepTimingEvents:
    forward_start: torch.cuda.Event = field(default_factory=_timing_event)
    forward_end: torch.cuda.Event = field(default_factory=_timing_event)
    drafter_start: torch.cuda.Event = field(default_factory=_timing_event)
    drafter_end: torch.cuda.Event = field(default_factory=_timing_event)


class StepTimingCollector:
    """Times the steps run inside ``collect``; record calls no-op outside it.

    Every step gets its own events, so the steps queue back-to-back and the
    block resolves them all behind one sync on the way out.
    """

    def __init__(self):
        self._collecting = False
        self._step: StepTimingEvents | None = None
        self._batch = (False, 0, 0)
        self._timed: list[tuple[StepTimingEvents, tuple[bool, int, int]]] = []

    @contextlib.contextmanager
    def collect(self) -> Iterator[list[StepTimingSample]]:
        """Time every step run in this block.

        The yielded list holds one sample per timed step once the block exits;
        it stays empty inside the block, where the timings are still on device.
        """
        samples: list[StepTimingSample] = []
        self._collecting = True
        try:
            yield samples
        finally:
            self._collecting = False
            timed, self._timed, self._step = self._timed, [], None
        if not timed:
            return
        # Same stream, issue order: once the last step is done, so are the rest.
        timed[-1][0].drafter_end.synchronize()
        samples.extend(
            StepTimingSample(
                events.forward_start.elapsed_time(events.forward_end),
                events.drafter_start.elapsed_time(events.drafter_end),
                num_target_tokens,
                num_reqs,
                full_cudagraph,
            )
            for events, (full_cudagraph, num_target_tokens, num_reqs) in timed
        )

    def record_batch(self, input_batch: "InputBatch", full_cudagraph: bool) -> None:
        """Costs from different execution modes must not share a cost curve."""
        self._batch = (full_cudagraph, input_batch.num_tokens, input_batch.num_reqs)

    def forward_start(self) -> None:
        if self._collecting:
            self._step = StepTimingEvents()
            self._step.forward_start.record()

    def forward_end(self) -> None:
        if self._step is not None:
            self._step.forward_end.record()

    def drafter_start(self) -> None:
        if self._step is not None:
            self._step.drafter_start.record()

    def drafter_end(self) -> None:
        """Ends the step: only steps that reach here have a draft cost."""
        if self._step is not None:
            self._step.drafter_end.record()
            self._timed.append((self._step, self._batch))
            self._step = None


_ASYNC_SLOT_LOCK = threading.Lock()
_ASYNC_SLOTS: list["_AsyncOutputSlot"] = []
_ASYNC_SLOT_LIMIT = 4


def _async_slot_limit() -> int:
    try:
        return max(1, int(os.environ.get("Q4_RUNTIME_ASYNC_SLOTS", "4")))
    except ValueError:
        return 4


class _AsyncOutputSlot:
    """Explicit per-output lease holding reusable pinned host buffers + event.

    A slot is acquired by exactly one AsyncOutput and is returned to the pool
    only after ``get_output()`` has synchronized the copy event and converted
    every slot-backed host array into Python output. Therefore a later step
    cannot overwrite a buffer that an unconsumed output still owns, and a
    shared global buffer is never used across live outputs.
    """

    __slots__ = (
        "_pooled",
        "_in_use",
        "event",
        "host_buffers",
        "np_views",
        "field_views",
    )

    def __init__(self, pooled: bool):
        self._pooled = pooled
        self._in_use = True
        self.event = torch.cuda.Event(blocking=True)
        self.host_buffers: dict[tuple[str, torch.dtype], torch.Tensor] = {}
        self.np_views: dict[
            tuple[str, torch.dtype, tuple[int, ...]], tuple[torch.Tensor, np.ndarray]
        ] = {}
        # Fast path: one cached (dtype, shape, view, ndarray) per field avoids
        # allocating key tuples on every decode step. Cleared implicitly when
        # a larger host buffer replaces the field's old buffer.
        self.field_views: dict[
            str, tuple[torch.dtype, torch.Size, torch.Tensor, np.ndarray]
        ] = {}

    def copy_to_np(
        self, field: str, x: torch.Tensor, use_fast: bool = True
    ) -> np.ndarray:
        if x.device.type == "cpu":
            return x.numpy()
        if use_fast:
            rec = self.field_views.get(field)
            if rec is not None and rec[0] == x.dtype and rec[1] == x.shape:
                view, np_view = rec[2], rec[3]
                view.copy_(x, non_blocking=True)
                return np_view
        buf_key = (field, x.dtype)
        view_key = (field, x.dtype, tuple(x.shape))
        cached = self.np_views.get(view_key)
        if cached is not None:
            view, np_view = cached
        else:
            buf = self.host_buffers.get(buf_key)
            numel = x.numel()
            if buf is None or buf.numel() < numel:
                try:
                    buf = torch.empty(
                        numel, dtype=x.dtype, device="cpu", pin_memory=True
                    )
                except Exception:
                    # Host pinned memory unavailable: preserve the original path.
                    return async_copy_to_np(x)
                self.host_buffers[buf_key] = buf
                # Drop views of the replaced buffer for this field/dtype.
                for k in [k for k in self.np_views if k[:2] == buf_key]:
                    del self.np_views[k]
                self.field_views.pop(field, None)
            view = buf[:numel].view(x.shape)
            np_view = view.numpy()
            self.np_views[view_key] = (view, np_view)
        if use_fast:
            self.field_views[field] = (x.dtype, x.shape, view, np_view)
        view.copy_(x, non_blocking=True)
        return np_view

    def release(self) -> None:
        if not self._pooled:
            return
        with _ASYNC_SLOT_LOCK:
            self._in_use = False


def _acquire_async_slot() -> _AsyncOutputSlot:
    limit = _async_slot_limit()
    with _ASYNC_SLOT_LOCK:
        for slot in _ASYNC_SLOTS:
            if not slot._in_use:
                slot._in_use = True
                return slot
        if len(_ASYNC_SLOTS) < limit:
            slot = _AsyncOutputSlot(pooled=True)
            _ASYNC_SLOTS.append(slot)
            return slot
    # All leased slots are still owned by unconsumed outputs. Never steal or
    # overwrite one: fall back to a private non-pooled slot.
    return _AsyncOutputSlot(pooled=False)


class AsyncOutput(AsyncModelRunnerOutput):
    def __init__(
        self,
        model_runner_output: ModelRunnerOutput,
        sampler_output: SamplerOutput,
        num_sampled_tokens: torch.Tensor,
        main_stream: torch.cuda.Stream,
        copy_stream: torch.cuda.Stream,
        check_ep_fault: bool,
        pending_aux_output: "PendingAuxOutput | None",
    ):
        # NOTE(woosuk): We must retain references to the GPU tensors,
        # as the copy operations are performed on a different CUDA stream than
        # the one where the tensors were created.
        self.model_runner_output = model_runner_output
        self.sampler_output = sampler_output
        self.num_sampled_tokens = num_sampled_tokens
        self.pending_aux_output = pending_aux_output
        use_slot = os.environ.get("Q4_RUNTIME_ASYNC_SLOT", "1") != "0"
        use_obj_opt = os.environ.get("Q4_RUNTIME_ASYNC_OBJ", "1") != "0"
        self._slot: _AsyncOutputSlot | None = (
            _acquire_async_slot() if use_slot else None
        )
        self._slot_consumed = False
        # Blocking (sleep) event to avoid busy-polling the CUDA driver lock.
        self.copy_event = (
            self._slot.event
            if self._slot is not None
            else torch.cuda.Event(blocking=True)
        )
        self._has_fault: torch.Tensor | None = None

        stream_ctx = None
        try:
            if use_obj_opt:
                # Inline the stream switch: avoid allocating a contextmanager
                # object on every decode step.
                torch.cuda.set_stream(copy_stream)
            else:
                stream_ctx = stream(copy_stream, main_stream)
                stream_ctx.__enter__()
            try:
                copy_stream.wait_stream(main_stream)

                if self._slot is not None:
                    self.sampled_token_ids = self._slot.copy_to_np(
                        "sampled_token_ids",
                        sampler_output.sampled_token_ids,
                        use_fast=use_obj_opt,
                    )
                else:
                    self.sampled_token_ids = async_copy_to_np(
                        sampler_output.sampled_token_ids
                    )
                self.logprobs_tensors: LogprobsTensors | None = None
                if sampler_output.logprobs_tensors is not None:
                    self.logprobs_tensors = (
                        sampler_output.logprobs_tensors.to_cpu_nonblocking()
                    )
                self.num_nans: np.ndarray | None = None
                if sampler_output.num_nans is not None:
                    if self._slot is not None:
                        self.num_nans = self._slot.copy_to_np(
                            "num_nans",
                            sampler_output.num_nans,
                            use_fast=use_obj_opt,
                        )
                    else:
                        self.num_nans = async_copy_to_np(sampler_output.num_nans)
                if self._slot is not None:
                    self.num_sampled_tokens_np = self._slot.copy_to_np(
                        "num_sampled_tokens",
                        num_sampled_tokens,
                        use_fast=use_obj_opt,
                    )
                else:
                    self.num_sampled_tokens_np = async_copy_to_np(num_sampled_tokens)
                self.sampling_mask_tensors: SamplingMaskTensors | None = None
                if sampler_output.sampling_mask_tensors is not None:
                    self.sampling_mask_tensors = (
                        sampler_output.sampling_mask_tensors.to_cpu_nonblocking()
                    )
                prompt_logprobs = self.model_runner_output.prompt_logprobs_dict
                if use_obj_opt and not prompt_logprobs:
                    # Empty dict is the common decode case. Reuse the existing
                    # empty mapping instead of building a new dict per step;
                    # no consumer mutates prompt_logprobs_dict in place.
                    self.prompt_logprobs_dict = prompt_logprobs
                else:
                    self.prompt_logprobs_dict = {
                        k: v.to_cpu_nonblocking() if v is not None else None
                        for k, v in prompt_logprobs.items()
                    }
                token_id_logprobs = (
                    self.model_runner_output.prompt_token_id_logprobs_dict
                )
                if use_obj_opt and not token_id_logprobs:
                    self.prompt_token_id_logprobs_dict = token_id_logprobs
                else:
                    self.prompt_token_id_logprobs_dict = {
                        k: v.to("cpu", non_blocking=True)
                        for k, v in token_id_logprobs.items()
                    }
                if self.pending_aux_output is not None:
                    num_rejected_np = (
                        self._slot.copy_to_np(
                            "num_rejected",
                            sampler_output.num_rejected,
                            use_fast=use_obj_opt,
                        )
                        if self._slot is not None
                        else async_copy_to_np(sampler_output.num_rejected)
                    )
                    self.pending_aux_output.enqueue_cpu_copy(
                        num_sampled=self.num_sampled_tokens_np,
                        num_rejected=num_rejected_np,
                    )
                if check_ep_fault:
                    has_fault = get_ep_all2all_manager().query_fault()
                    self._has_fault = has_fault.to("cpu", non_blocking=True)
                self.copy_event.record(copy_stream)
            finally:
                if use_obj_opt:
                    torch.cuda.set_stream(main_stream)
                else:
                    stream_ctx.__exit__(None, None, None)
        except Exception:
            if self._slot is not None:
                self._slot.release()
                self._slot = None
            raise

    def get_output(self) -> ModelRunnerOutput:
        if self._slot_consumed:
            raise RuntimeError("AsyncOutput.get_output() may only be called once")
        self._slot_consumed = True
        slot = self._slot
        try:
            self.copy_event.synchronize()

            # NOTE(woosuk): The following code is to ensure compatibility with
            # the existing model runner.
            # Going forward, we should keep the data structures as NumPy arrays
            # rather than Python lists.
            sampled_token_ids: list[list[int]] = self.sampled_token_ids.tolist()
            num_sampled_tokens: list[int] = self.num_sampled_tokens_np.tolist()
            for token_ids, num_tokens in zip(sampled_token_ids, num_sampled_tokens):
                del token_ids[num_tokens:]
            self.model_runner_output.sampled_token_ids = sampled_token_ids

            if self.sampling_mask_tensors is not None:
                self.model_runner_output.sampling_masks = (
                    self.sampling_mask_tensors.tolists(self.num_sampled_tokens_np)
                )

            if self.num_nans is not None:
                self.model_runner_output.num_nans_in_logits = dict(
                    zip(self.model_runner_output.req_ids, self.num_nans.tolist())
                )
                if envs.VLLM_RAISE_ON_LOGIT_NANS:
                    raise_if_nan_logits(self.model_runner_output.num_nans_in_logits)

            if self.logprobs_tensors is not None:
                self.model_runner_output.logprobs = self.logprobs_tensors.tolists()
            self.model_runner_output.prompt_logprobs_dict = self.prompt_logprobs_dict
            self.model_runner_output.prompt_token_id_logprobs_dict = (
                self.prompt_token_id_logprobs_dict
            )
            if self.pending_aux_output is not None:
                self.model_runner_output.aux_output_connector_output = (
                    self.pending_aux_output.process_output()
                )

            if self._has_fault is not None and self._has_fault.item():
                mask = get_ep_all2all_manager().query_active_mask()
                raise RuntimeError(
                    "Fault detected in EP all2all communication: "
                    "one or more ranks timed out during dispatch/combine. "
                    f"Mask: {mask.cpu().tolist()}"
                )

            return self.model_runner_output
        finally:
            self._slot = None
            if slot is not None:
                slot.release()


class AsyncPoolingOutput(AsyncModelRunnerOutput):
    def __init__(
        self,
        model_runner_output: ModelRunnerOutput,
        pooler_output: PoolerOutput,
        finished_mask: list[bool],
        main_stream: torch.cuda.Stream,
        copy_stream: torch.cuda.Stream,
    ):
        self.model_runner_output = model_runner_output
        self.pooler_output = pooler_output
        # Blocking (sleep) event to avoid busy-polling the CUDA driver lock.
        self.copy_event = torch.cuda.Event(blocking=True)

        with stream(copy_stream, main_stream):
            copy_stream.wait_stream(main_stream)
            if isinstance(self.pooler_output, torch.Tensor) and all(finished_mask):
                self.pooler_output_cpu: PoolerOutput = self.pooler_output.to(
                    "cpu", non_blocking=True
                )
            else:
                outputs = (
                    self.pooler_output.unbind()
                    if isinstance(self.pooler_output, torch.Tensor)
                    else self.pooler_output
                )
                self.pooler_output_cpu = [
                    None
                    if output is None or not is_finished
                    else output.to("cpu", non_blocking=True)
                    for output, is_finished in zip(outputs, finished_mask, strict=True)
                ]
            self.copy_event.record(copy_stream)

    def get_output(self) -> ModelRunnerOutput:
        if isinstance(self.pooler_output_cpu, torch.Tensor):
            pooler_output = list(self.pooler_output_cpu.unbind(dim=0))
        else:
            pooler_output = self.pooler_output_cpu
        self.copy_event.synchronize()
        self.model_runner_output.pooler_output = pooler_output
        return self.model_runner_output


def async_copy_to_np(x: torch.Tensor) -> np.ndarray:
    return x.to("cpu", non_blocking=True, copy=True).numpy()


@contextlib.contextmanager
def stream(to_stream: torch.cuda.Stream, from_stream: torch.cuda.Stream):
    """Lightweight version of torch.cuda.stream() context manager which
    avoids current_stream and device lookups.
    """
    try:
        torch.cuda.set_stream(to_stream)
        yield
    finally:
        torch.cuda.set_stream(from_stream)
