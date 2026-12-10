"""SIMULATION ONLY — a stand-in for the vLLM / DCU runtime on one card.

This module models, on a plain CPU node, the runtime behaviours an acceptance
drill can reason about without a real accelerator:

* a block-level memory allocator over a fixed 63.98 GiB card with the vLLM
  ``gpu_memory_utilization = 0.95`` gate;
* streams and events, with ordering / cross-stream synchronisation checks;
* an OOM injection point at the utilisation threshold;
* a device-lost / context-invalidated state.

**It never opens a device, never loads weights, and never touches a real driver
or kernel.** A green test here simulates the *shape* of the failure path; it does
NOT validate the real DCU kernel, driver or firmware. See
``acceptance/reports/runtime_sim_audit.md`` for the per-area conclusions and the
explicit list of what still has to be checked on hardware.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

GIB = 1024 ** 3

#: Single-card capacity used by the drill (matches the target gfx936 / BW1000
#: part the acceptance reports track).
TOTAL_MEMORY_BYTES = int(round(63.98 * GIB))

#: vLLM default memory utilisation gate; vLLM may use at most this fraction of
#: the card, the rest stays for the driver / framework / fragmentation headroom.
DEFAULT_MEM_UTILIZATION = 0.95

#: All allocations are rounded up to this alignment, like a real block allocator.
ALIGNMENT = 256


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class RuntimeSimError(RuntimeError):
    """Base class for every failure raised by this simulator."""


class SimOutOfMemoryError(RuntimeSimError):
    """Allocation could not be satisfied, mirroring an OOM from the runtime.

    The real runtime surfaces OOM as a device-side allocation failure that
    aborts the request (it must not silently shrink the working set or swap to
    a cheaper path). The attributes below carry the locatable detail the upper
    layer would log.
    """

    def __init__(self, requested: int, largest_free: int, free_total: int,
                 utilization: float, region: str = "device"):
        self.requested = requested
        self.largest_free = largest_free
        self.free_total = free_total
        self.utilization = utilization
        self.region = region
        super().__init__(
            f"[sim-oom] out of memory on {region}: requested={requested} B "
            f"largest_free_block={largest_free} B free_total={free_total} B "
            f"utilization_gate={utilization:.2f}"
        )


class SimSyncViolationError(RuntimeSimError):
    """A stream/event ordering rule was broken.

    Covers: waiting on an event that was never recorded, reading a buffer whose
    producer lives on another stream without an intervening event, and a
    same-stream ordering break.
    """


class SimDeviceLostError(RuntimeSimError):
    """The simulated device is lost / its context is invalidated."""

    def __init__(self, device_id: int, reason: str, last_op: Optional[int]):
        self.device_id = device_id
        self.reason = reason
        self.last_op = last_op
        super().__init__(
            f"[sim-device-lost] device {device_id} lost: {reason} "
            f"(last_op={last_op})"
        )


# --------------------------------------------------------------------------- #
# Memory allocator simulation
# --------------------------------------------------------------------------- #
@dataclass
class _Block:
    offset: int
    size: int


class SimAllocator:
    """First-fit block allocator over the vLLM-usable portion of one card.

    Free blocks are kept sorted by offset; allocation splits a block, free
    merges it with neighbours. Fragmentation is reported as the gap between the
    largest free block and total free space (a real runtime cannot hand out one
    contiguous tensor larger than its largest free block even when total free
    looks ample).
    """

    def __init__(self, total_bytes: int = TOTAL_MEMORY_BYTES,
                 utilization: float = DEFAULT_MEM_UTILIZATION):
        self.total_bytes = total_bytes
        self.utilization = utilization
        self.usable_bytes = int(total_bytes * utilization)
        self._free: List[_Block] = [_Block(0, self.usable_bytes)]
        self._allocated: Dict[int, Tuple[int, int]] = {}
        self._next_handle = 0
        #: When set, the next allocate() fails regardless of free space, to
        #: inject a threshold-edge OOM the upper layer must surface explicitly.
        self.inject_oom = False

    # -- helpers ----------------------------------------------------------- #
    @staticmethod
    def _align(n: int) -> int:
        return (n + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT

    # -- API --------------------------------------------------------------- #
    def allocate(self, nbytes: int, tag: str = "") -> int:
        if nbytes <= 0:
            raise ValueError("sim allocator: allocation size must be positive")
        if self.inject_oom:
            self.inject_oom = False
            raise SimOutOfMemoryError(nbytes, self.largest_free_block(),
                                      self.free_bytes, self.utilization,
                                      region=f"device-injected:{tag}")
        need = self._align(nbytes)
        if need > self.usable_bytes:
            raise SimOutOfMemoryError(need, self.largest_free_block(),
                                      self.free_bytes, self.utilization)
        for idx, block in enumerate(self._free):
            if block.size >= need:
                offset = block.offset
                if block.size == need:
                    self._free.pop(idx)
                else:
                    self._free[idx] = _Block(offset + need, block.size - need)
                self._next_handle += 1
                self._allocated[self._next_handle] = (offset, need)
                return self._next_handle
        raise SimOutOfMemoryError(need, self.largest_free_block(),
                                  self.free_bytes, self.utilization)

    def free(self, handle: int) -> None:
        if handle not in self._allocated:
            raise KeyError(f"sim allocator: unknown handle {handle}")
        offset, size = self._allocated.pop(handle)
        self._free.append(_Block(offset, size))
        self._free.sort(key=lambda b: b.offset)
        # Merge with neighbours.
        merged: List[_Block] = []
        for block in self._free:
            if merged and merged[-1].offset + merged[-1].size == block.offset:
                merged[-1] = _Block(merged[-1].offset,
                                     merged[-1].size + block.size)
            else:
                merged.append(block)
        self._free = merged

    # -- stats ------------------------------------------------------------- #
    @property
    def allocated_bytes(self) -> int:
        return sum(size for _, size in self._allocated.values())

    @property
    def free_bytes(self) -> int:
        return sum(b.size for b in self._free)

    def largest_free_block(self) -> int:
        return max((b.size for b in self._free), default=0)

    def fragment_ratio(self) -> float:
        """1 - largest_free / free_total; 0 = unfragmented, near 1 = split up."""
        total = self.free_bytes
        if total == 0:
            return 0.0
        return 1.0 - self.largest_free_block() / total

    def max_allocatable(self) -> int:
        """Largest single allocation the allocator can hand out right now."""
        return self.largest_free_block()

    def stats(self) -> Dict[str, object]:
        return {
            "total_bytes": self.total_bytes,
            "usable_bytes": self.usable_bytes,
            "utilization": self.utilization,
            "allocated_bytes": self.allocated_bytes,
            "free_bytes": self.free_bytes,
            "largest_free_block": self.largest_free_block(),
            "fragment_ratio": round(self.fragment_ratio(), 6),
            "blocks_free": len(self._free),
            "allocations": len(self._allocated),
        }


# --------------------------------------------------------------------------- #
# Streams, events and ordering
# --------------------------------------------------------------------------- #
@dataclass
class SimEvent:
    event_id: int
    recorded_stream: Optional["SimStream"] = None
    recorded_op: Optional[int] = None
    waited_by: List[Tuple["SimStream", int]] = field(default_factory=list)

    @property
    def recorded(self) -> bool:
        return self.recorded_stream is not None


@dataclass
class _Op:
    op_id: int
    stream: "SimStream"
    kind: str  # "read" | "write"
    buffers: List[str]
    tag: str


class SimStream:
    def __init__(self, runtime: "SimRuntime", name: str):
        self.runtime = runtime
        self.name = name
        self.ops: List[_Op] = []

    # -- ordering primitives ------------------------------------------------ #
    def record(self, event: SimEvent) -> None:
        self.runtime.device.check()
        if event.recorded:
            raise SimSyncViolationError(
                f"event {event.event_id} already recorded on "
                f"{event.recorded_stream.name}")
        op = self.ops[-1] if self.ops else None
        event.recorded_stream = self
        event.recorded_op = op.op_id if op else None

    def wait(self, event: SimEvent) -> None:
        self.runtime.device.check()
        if not event.recorded:
            raise SimSyncViolationError(
                f"wait on event {event.event_id} that was never recorded")
        op = self.ops[-1] if self.ops else None
        event.waited_by.append((self, op.op_id if op else None))

    # -- submission --------------------------------------------------------- #
    def submit(self, kind: str, buffers: List[str], tag: str = "") -> _Op:
        self.runtime.device.check()
        op = self.runtime._next_op(kind, self, buffers, tag)
        self.ops.append(op)
        self.runtime._check_dependencies(op)
        return op


class SimRuntime:
    """Owns the allocator, streams, events and device state for one simulation.

    A fresh runtime is healthy and empty. ``lose_device`` simulates a device
    reset / hang / context loss; afterwards every allocator and stream call
    raises :class:`SimDeviceLostError`.
    """

    def __init__(self, total_bytes: int = TOTAL_MEMORY_BYTES,
                 utilization: float = DEFAULT_MEM_UTILIZATION,
                 device_id: int = 0):
        self.allocator = SimAllocator(total_bytes, utilization)
        self.device = SimDevice(device_id)
        self._streams: Dict[str, SimStream] = {}
        self._events: List[SimEvent] = []
        self._ops: List[_Op] = []
        self._last_writer: Dict[str, _Op] = {}
        self._next_op_id = 0
        self._next_event_id = 0

    # -- device ------------------------------------------------------------ #
    def stream(self, name: str) -> SimStream:
        if name not in self._streams:
            self._streams[name] = SimStream(self, name)
        return self._streams[name]

    def event(self) -> SimEvent:
        self._next_event_id += 1
        ev = SimEvent(self._next_event_id)
        self._events.append(ev)
        return ev

    def lose_device(self, reason: str) -> None:
        self.device.lose(reason, last_op=self._ops[-1].op_id if self._ops else None)

    # -- allocation passthrough -------------------------------------------- #
    def allocate(self, nbytes: int, tag: str = "") -> int:
        self.device.check()
        return self.allocator.allocate(nbytes, tag)

    def free(self, handle: int) -> None:
        self.allocator.free(handle)

    # -- internal ---------------------------------------------------------- #
    def _next_op(self, kind: str, stream: SimStream,
                 buffers: List[str], tag: str) -> _Op:
        self._next_op_id += 1
        op = _Op(self._next_op_id, stream, kind, list(buffers), tag)
        self._ops.append(op)
        return op

    def _check_dependencies(self, op: _Op) -> None:
        if op.kind != "read":
            for buf in op.buffers:
                self._last_writer[buf] = op
            return
        for buf in op.buffers:
            writer = self._last_writer.get(buf)
            if writer is None or writer.stream is op.stream:
                continue  # same-stream FIFO ordering, or no prior writer
            if not self._event_synchronised(writer, op):
                raise SimSyncViolationError(
                    f"op {op.op_id} on stream {op.stream.name} reads '{buf}' "
                    f"written by op {writer.op_id} on stream "
                    f"{writer.stream.name} without an intervening event")

    def _event_synchronised(self, writer: _Op, reader: _Op) -> bool:
        """True if an event recorded after the writer was waited on reader's stream.

        Stream order is FIFO like the real runtime: once a stream has waited on
        an event, every later op on that stream is synchronised with whatever
        the event ordered.
        """
        for ev in self._events:
            if not ev.recorded:
                continue
            if ev.recorded_stream is not writer.stream:
                continue
            if ev.recorded_op is not None and ev.recorded_op < writer.op_id:
                continue
            if any(stream is reader.stream for stream, _ in ev.waited_by):
                return True
        return False


@dataclass
class SimDevice:
    """Health / loss state for the simulated card."""

    device_id: int
    lost: bool = False
    reason: Optional[str] = None
    last_op: Optional[int] = None

    def lose(self, reason: str, last_op: Optional[int] = None) -> None:
        self.lost = True
        self.reason = reason
        self.last_op = last_op

    def check(self, op: Optional[int] = None) -> None:
        if self.lost:
            raise SimDeviceLostError(
                self.device_id, self.reason or "unspecified loss",
                self.last_op if op is None else op)
