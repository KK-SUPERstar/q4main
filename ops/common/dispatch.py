"""Single entry point for every tuned kernel that has a shared library.

Two rules that matter for acceptance:

* A feature the registry has not enabled is never launched. The caller gets
  False and must run its reference path, so a default-off feature costs nothing
  and cannot be "accidentally on".
* The counter is bumped only after the launch returns 0. A refused shape or a
  failed launch never inflates the number that acceptance reads.
"""
from __future__ import annotations

import ctypes
import os
from typing import Dict, Optional

from . import opt_boot

FIDS = {
    "gemv": "b01.gemv_dispatch",
    "moe": "b04.moe_grouped",
    "gdn_decode": "b05.gdn_decode_v3",
    "gdn_conv1d": "b05.gdn_conv1d_v1",
}

# Q4_OPS_LIBDIR first (set by config/env.sh on the target box), then the repo's
# own lib/ (ops/common/dispatch.py -> ../../lib), then a co-located lib/.
_HERE = os.path.dirname(os.path.abspath(__file__))
_SEARCH = (
    os.environ.get("Q4_OPS_LIBDIR"),
    os.path.normpath(os.path.join(_HERE, "..", "..", "lib")),
    os.path.join(_HERE, "lib"),
)


class Ops:
    def __init__(self) -> None:
        self.lib: Dict[str, ctypes.CDLL] = {}
        self.errors: Dict[str, str] = {}
        self.loaded_dir = ""
        d = next((p for p in _SEARCH if p and os.path.isdir(p)), "")
        self.loaded_dir = d
        if not d:
            return
        for mod in ("gemv", "moe", "gdn"):
            p = os.path.join(d, f"libq4{mod}.so")
            if not os.path.exists(p):
                self.errors[mod] = "missing"
                continue
            try:
                self.lib[mod] = ctypes.CDLL(p)
            except Exception as e:                       # noqa: BLE001
                self.errors[mod] = str(e)

    # -- helpers ----------------------------------------------------------
    def _enabled(self, key: str) -> bool:
        fid = FIDS[key]
        res = opt_boot.BOOT.res.get(fid)
        return bool(res and res.enabled)

    def _count(self, key: str) -> None:
        opt_boot.note_call(FIDS[key])

    def status(self) -> dict:
        return {"libdir": self.loaded_dir,
                "libraries": sorted(self.lib),
                "errors": self.errors,
                "enabled": {k: self._enabled(k) for k in FIDS if k in
                            ("gemv", "moe", "gdn_decode", "gdn_conv1d")}}

    # -- kernels ----------------------------------------------------------
    def gemv(self, w: int, x: int, y: int, n: int, k: int) -> bool:
        lib = self.lib.get("gemv")
        if not lib or not self._enabled("gemv"):
            return False
        impl = ctypes.c_int(-1)
        rc = lib.q4_gemv_f16(ctypes.c_void_p(w), ctypes.c_void_p(x),
                             ctypes.c_void_p(y), n, k, ctypes.byref(impl))
        if rc != 0:
            return False
        self._count("gemv")
        return True

    def moe_fused(self, w: int, x: int, y: int, e: int, n: int, k: int, m: int) -> bool:
        lib = self.lib.get("moe")
        if not lib or not self._enabled("moe"):
            return False
        rows = int(lib.q4_moe_pick(m))
        rc = lib.q4_moe_fused(ctypes.c_void_p(w), ctypes.c_void_p(x), ctypes.c_void_p(y),
                              e, n, k, m, rows, None)
        if rc != 0:
            return False
        self._count("moe")
        return True

    def gdn_decode(self, s: int, q: int, k: int, v: int, beta: int, g: int, o: int,
                   hv: int, hk: int, d: int, block: int = 128) -> bool:
        lib = self.lib.get("gdn")
        if not lib or not self._enabled("gdn_decode"):
            return False
        rc = lib.q4_gdn_decode(ctypes.c_void_p(s), ctypes.c_void_p(q), ctypes.c_void_p(k),
                              ctypes.c_void_p(v), ctypes.c_void_p(beta), ctypes.c_void_p(g),
                              ctypes.c_void_p(o), hv, hk, d, block, None)
        if rc != 0:
            return False
        self._count("gdn_decode")
        return True

    def gdn_conv1d(self, x: int, w: int, b: int, y: int, t: int, c: int, kk: int) -> bool:
        lib = self.lib.get("gdn")
        if not lib or not self._enabled("gdn_conv1d"):
            return False
        rc = lib.q4_gdn_conv1d(ctypes.c_void_p(x), ctypes.c_void_p(w), ctypes.c_void_p(b),
                               ctypes.c_void_p(y), t, c, kk, None)
        if rc != 0:
            return False
        self._count("gdn_conv1d")
        return True


OPS = Ops()
