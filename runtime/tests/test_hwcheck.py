import pytest

from q4runtime import hwcheck
from q4runtime.hwcheck import DeviceInfo, HardwareUnavailable, require


def test_matching_device_passes():
    info = DeviceInfo(arch="gfx936", count=2, vram_bytes=64 * 2**30, source="fake")
    assert require("gfx936", 2, info=info) is info


def test_wrong_arch_is_refused():
    info = DeviceInfo(arch="gfx928", count=2, vram_bytes=32 * 2**30, source="fake")
    with pytest.raises(RuntimeError) as ei:
        require("gfx936", 2, info=info)
    assert "arch mismatch" in str(ei.value)


def test_too_few_cards_refused():
    info = DeviceInfo(arch="gfx936", count=1, vram_bytes=64 * 2**30, source="fake")
    with pytest.raises(RuntimeError) as ei:
        require("gfx936", 2, info=info)
    assert "device count" in str(ei.value)


def test_no_device_raises_unavailable(monkeypatch):
    monkeypatch.setattr(hwcheck, "probe", lambda: None)
    with pytest.raises(HardwareUnavailable):
        require("gfx936", 2, info=None)


def test_mixed_arch_string_never_matches():
    info = DeviceInfo(arch="gfx928/gfx936", count=2, vram_bytes=1, source="fake")
    with pytest.raises(RuntimeError):
        require("gfx936", 2, info=info)
