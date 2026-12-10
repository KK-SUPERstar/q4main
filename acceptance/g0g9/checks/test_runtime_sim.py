"""A07 — GPU Runtime 行为仿真用例（SIMULATION ONLY，不等同真机验收）。

These tests drive :mod:`acceptance.g0g9.rt_sim.runtime_sim`, a CPU-side stand-in
for the runtime's allocator, streams/events, OOM and device-loss paths. Every
case is explicitly a simulation: no device is opened, no weight is loaded, and
a pass here does NOT validate the real DCU kernel/driver/firmware path. Real
hardware checks remain listed in ``acceptance/reports/runtime_sim_audit.md``.
"""
from __future__ import annotations

import pytest

from ..rt_sim import runtime_sim as rs

# These cases are simulation-only: the module docstring and the ``_sim`` file
# name mark them as such; they do not open a device or stand in for hardware
# acceptance.



# --------------------------------------------------------------------------- #
# 1. 显存分配器仿真
# --------------------------------------------------------------------------- #
def test_card_capacity_and_utilization_gate():
    """63.98 GiB card, vLLM 0.95 utilisation gate is honoured by the allocator."""
    alloc = rs.SimAllocator()
    stats = alloc.stats()
    assert stats["total_bytes"] == rs.TOTAL_MEMORY_BYTES
    assert abs(stats["total_bytes"] / rs.GIB - 63.98) < 1e-9
    assert stats["utilization"] == rs.DEFAULT_MEM_UTILIZATION
    assert stats["usable_bytes"] == int(round(rs.TOTAL_MEMORY_BYTES * 0.95))
    assert stats["allocated_bytes"] == 0
    assert stats["free_bytes"] == stats["usable_bytes"]


def test_allocate_and_free_recovers_space():
    alloc = rs.SimAllocator()
    h1 = alloc.allocate(1024 * 1024, "kv-cache")
    h2 = alloc.allocate(4 * 1024 * 1024, "activations")
    assert alloc.allocated_bytes == 5 * 1024 * 1024
    alloc.free(h1)
    alloc.free(h2)
    assert alloc.allocated_bytes == 0
    assert alloc.free_bytes == alloc.usable_bytes
    assert alloc.largest_free_block() == alloc.usable_bytes


def test_fragmentation_reports_largest_block_vs_total_free():
    """An occupied middle block splits free space; largest block < free total."""
    alloc = rs.SimAllocator()
    left = alloc.allocate(10 * rs.GIB, "left")
    small = alloc.allocate(1 * rs.GIB, "middle")
    right = alloc.allocate(10 * rs.GIB, "right")
    alloc.free(left)
    alloc.free(right)  # middle still occupied -> free list is fragmented
    assert alloc.free_bytes == alloc.usable_bytes - 1 * rs.GIB
    assert alloc.largest_free_block() < alloc.free_bytes
    assert alloc.fragment_ratio() > 0.0
    alloc.free(small)
    assert alloc.fragment_ratio() == 0.0


def test_ooms_raise_explicitly_instead_of_silently_succeeding():
    """A request past the usable region must raise, not hand out partial memory."""
    alloc = rs.SimAllocator()
    with pytest.raises(rs.SimOutOfMemoryError) as ei:
        alloc.allocate(2 * rs.TOTAL_MEMORY_BYTES, "oversubscribed")
    err = ei.value
    assert err.requested > alloc.usable_bytes
    assert err.largest_free == alloc.largest_free_block()
    # The error carries locatable detail, not a generic message.
    assert "sim-oom" in str(err)
    assert err.utilization == rs.DEFAULT_MEM_UTILIZATION


def test_allocator_rejects_non_positive_size():
    alloc = rs.SimAllocator()
    with pytest.raises(ValueError):
        alloc.allocate(0)


# --------------------------------------------------------------------------- #
# 2. Stream / Event / 同步顺序
# --------------------------------------------------------------------------- #
def test_cross_stream_with_event_synchronisation_passes():
    """Producer on s0, event recorded, consumer on s1 waits on it."""
    rt = rs.SimRuntime()
    s0, s1 = rt.stream("s0"), rt.stream("s1")
    ev = rt.event()
    s0.submit("write", ["buf"])
    s0.record(ev)
    s1.wait(ev)
    s1.submit("read", ["buf"])  # must not raise


def test_cross_stream_data_dep_without_event_fails():
    """Reader on another stream with no event sync is a real ordering bug."""
    rt = rs.SimRuntime()
    s0, s1 = rt.stream("s0"), rt.stream("s1")
    s0.submit("write", ["buf"])
    with pytest.raises(rs.SimSyncViolationError) as ei:
        s1.submit("read", ["buf"])
    assert "without an intervening event" in str(ei.value)


def test_wait_on_unrecorded_event_fails():
    rt = rs.SimRuntime()
    s1 = rt.stream("s1")
    ev = rt.event()  # never recorded
    with pytest.raises(rs.SimSyncViolationError) as ei:
        s1.wait(ev)
    assert "never recorded" in str(ei.value)


def test_same_stream_fifo_order_is_valid():
    """Same-stream write then read follows FIFO; no event is required."""
    rt = rs.SimRuntime()
    s0 = rt.stream("s0")
    s0.submit("write", ["buf"])
    s0.submit("read", ["buf"])


def test_event_double_record_is_rejected():
    rt = rs.SimRuntime()
    s0, s1 = rt.stream("s0"), rt.stream("s1")
    ev = rt.event()
    s0.record(ev)
    with pytest.raises(rs.SimSyncViolationError):
        s1.record(ev)


# --------------------------------------------------------------------------- #
# 3. OOM 注入（0.95 门槛边缘）
# --------------------------------------------------------------------------- #
def test_injected_oom_at_threshold_is_surfaced_explicitly():
    """Inject failure on the post-weights allocation; error must propagate."""
    rt = rs.SimRuntime()
    rt.allocate(60 * rs.GIB, "weights")
    rt.allocator.inject_oom = True  # fail the next allocation at the edge
    with pytest.raises(rs.SimOutOfMemoryError) as ei:
        rt.allocate(10 * rs.GIB, "kv-cache")
    assert ei.value.requested == 10 * rs.GIB
    # Weights that were allocated before the failure stay accounted for.
    assert rt.allocator.allocated_bytes == 60 * rs.GIB


def test_oom_does_not_silently_fall_back_to_lower_perf_path():
    """The upper layer must raise; it must not return a partial/downscaled result."""
    rt = rs.SimRuntime()
    rt.allocate(60 * rs.GIB, "weights")
    rt.allocator.inject_oom = True
    raised = False
    try:
        rt.allocate(10 * rs.GIB, "kv-cache")
    except rs.SimOutOfMemoryError:
        raised = True
    assert raised, "upper layer swallowed OOM instead of surfacing it"


# --------------------------------------------------------------------------- #
# 4. 设备丢失 / 上下文失效
# --------------------------------------------------------------------------- #
def test_device_lost_blocks_both_allocation_and_stream_ops():
    rt = rs.SimRuntime()
    rt.lose_device("simulated device hang; context invalidated")
    with pytest.raises(rs.SimDeviceLostError):
        rt.allocate(1024)
    with pytest.raises(rs.SimDeviceLostError):
        rt.stream("s0").submit("write", ["buf"])


def test_device_lost_error_is_locatable():
    rt = rs.SimRuntime()
    rt.stream("s0").submit("write", ["buf"])
    rt.lose_device("simulated reset after hang")
    with pytest.raises(rs.SimDeviceLostError) as ei:
        rt.allocate(1024)
    err = ei.value
    assert err.device_id == 0
    assert err.reason == "simulated reset after hang"
    assert err.last_op is not None
    assert "device 0 lost" in str(err)


# --------------------------------------------------------------------------- #
# 5. 仿真边界声明
# --------------------------------------------------------------------------- #
def test_simulator_opens_no_real_device():
    """The simulator holds only Python state; there is no handle to a real card."""
    rt = rs.SimRuntime()
    assert not hasattr(rt, "device_handle")
    assert rt.device.lost is False
    # Every object is in-process state; no file/socket/process is touched.
    assert rt.allocator.stats()["allocations"] == 0
