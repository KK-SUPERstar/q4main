"""ctypes bindings for the three native operator libraries.

Signatures are declared explicitly - without argtypes a 64-bit pointer is
passed as a 32-bit int and the kernel reads garbage, which looks like a
numerical bug rather than the calling-convention bug it is.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Optional

_c = ctypes
_VP = ctypes.c_void_p
_I = ctypes.c_int
_INT_P = ctypes.POINTER(ctypes.c_int)


class NativeOps:
    """Loads libq4gemv / libq4moe / libq4gdn and exposes typed calls."""

    def __init__(self, ops_dir) -> None:
        self.dir = Path(ops_dir)
        self.libs = {}
        for name in ("libq4gemv.so", "libq4moe.so", "libq4gdn.so"):
            p = self.dir / name
            if not p.is_file():
                raise FileNotFoundError(f"operator library missing: {p}")
            self.libs[name] = ctypes.CDLL(str(p), mode=ctypes.RTLD_GLOBAL)
        self._bind()

    def _bind(self) -> None:
        g = self.libs["libq4gemv.so"]
        g.q4_gemv_f16.argtypes = [_VP, _VP, _VP, _I, _I, _INT_P]
        g.q4_gemv_f16.restype = _I
        g.q4_gemv_pick.argtypes = [_I, _I]
        g.q4_gemv_pick.restype = _I
        g.q4_probe.argtypes = []
        g.q4_probe.restype = ctypes.c_char_p

        m = self.libs["libq4moe.so"]
        m.q4_moe_fused.argtypes = [_VP, _VP, _VP, _I, _I, _I, _I, _I, _VP]
        m.q4_moe_fused.restype = _I
        m.q4_moe_pick.argtypes = [_I]
        m.q4_moe_pick.restype = _I

        d = self.libs["libq4gdn.so"]
        d.q4_gdn_decode.argtypes = [_VP, _VP, _VP, _VP, _VP, _VP, _VP,
                                    _I, _I, _I, _I, _VP]
        d.q4_gdn_decode.restype = _I
        d.q4_gdn_conv1d.argtypes = [_VP, _VP, _VP, _VP, _I, _I, _I, _VP]
        d.q4_gdn_conv1d.restype = _I

    # -- calls ---------------------------------------------------------
    def gemv(self, W, x, y, N: int, K: int) -> int:
        impl = ctypes.c_int(-1)
        rc = self.libs["libq4gemv.so"].q4_gemv_f16(
            W.data_ptr(), x.data_ptr(), y.data_ptr(), N, K, ctypes.byref(impl))
        return int(rc)

    def gemv_pick(self, N: int, K: int) -> int:
        return int(self.libs["libq4gemv.so"].q4_gemv_pick(N, K))

    def moe(self, W, X, Y, E: int, N: int, K: int, M: int, rows: int,
            stream: int = 0) -> int:
        return int(self.libs["libq4moe.so"].q4_moe_fused(
            W.data_ptr(), X.data_ptr(), Y.data_ptr(),
            E, N, K, M, rows, ctypes.c_void_p(stream)))

    def moe_pick(self, M: int) -> int:
        return int(self.libs["libq4moe.so"].q4_moe_pick(M))

    def gdn_decode(self, S, q, k, v, beta, g, o,
                   Hv: int, Hk: int, D: int, block: int = 128,
                   stream: int = 0) -> int:
        return int(self.libs["libq4gdn.so"].q4_gdn_decode(
            S.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr(),
            beta.data_ptr(), g.data_ptr(), o.data_ptr(),
            Hv, Hk, D, block, ctypes.c_void_p(stream)))

    def gdn_conv1d(self, x, w, b, y, T: int, C: int, K: int,
                   stream: int = 0) -> int:
        return int(self.libs["libq4gdn.so"].q4_gdn_conv1d(
            x.data_ptr(), w.data_ptr(), b.data_ptr(), y.data_ptr(),
            T, C, K, ctypes.c_void_p(stream)))

    def probe(self) -> Optional[str]:
        raw = self.libs["libq4gemv.so"].q4_probe()
        return raw.decode(errors="replace") if raw else None


def current_stream() -> int:
    """hipStream_t for the active torch stream (0 = default stream)."""
    try:
        import torch
        if torch.cuda.is_available():
            return int(torch.cuda.current_stream().cuda_stream)
    except Exception:
        pass
    return 0


def sync() -> None:
    import torch
    torch.cuda.synchronize()
