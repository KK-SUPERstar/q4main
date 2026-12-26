"""TP communication backends: RCCL baseline and Host AR 1-CTA candidate."""
from __future__ import annotations

import ctypes
import os
from typing import Dict, Optional

import torch
import torch.distributed as dist

from .weights import NATIVE_DIR
import sys

if str(NATIVE_DIR) not in sys.path:
    sys.path.insert(0, str(NATIVE_DIR))
import mono_engine as me  # noqa: E402


def stream_ptr() -> ctypes.c_void_p:
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


class RcclComm:
    name = "rccl"

    def __init__(self):
        self.calls = 0

    def allreduce(self, buf: torch.Tensor, n: Optional[int] = None) -> None:
        dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        self.calls += 1

    def stats(self) -> Dict:
        return {"backend": "rccl", "calls": self.calls}


class HostArComm:
    """Host-pinned peer allreduce using the 1-CTA q4_target_host_ar_nt kernel.

    The device epoch is incremented inside the kernel (Graph replay safe).
    This wrapper adds argument checking and host-visible epoch/flag counters; it
    does not add a watchdog to the in-kernel peer wait (documented hard boundary).
    """

    name = "hostar"

    def __init__(
        self,
        rank: int,
        M: int,
        target_lib,
        *,
        nt: int = 1024,
        shm_name: Optional[str] = None,
        maxn: int = 8192,
    ):
        self.rank = int(rank)
        self.M = int(M)
        self.n = self.M * 2048
        self.nt = int(nt)
        self.target = target_lib
        self.peer = me.PeerComm(self.rank, maxn=maxn, shm_name=shm_name)
        self.pc = self.peer.pc
        self.calls = 0
        self._validate_launch()
        self._flags_ptr = self.peer._base + 65536

    def _validate_launch(self) -> None:
        if self.n <= 0 or self.n > 8192 or (self.n & 1):
            raise ValueError(f"Host AR unsupported n={self.n}")
        if self.nt < 1 or self.nt > 1024 or (self.nt & 31):
            raise ValueError(f"Host AR unsupported nt={self.nt}")

    def allreduce(self, buf: torch.Tensor, n: Optional[int] = None) -> None:
        n_eff = self.n if n is None else int(n)
        if n_eff != self.n:
            self._validate_n(n_eff)
        rc = self.target.q4_target_host_ar_nt_launch(
            ctypes.c_void_p(buf.data_ptr()), n_eff,
            ctypes.byref(self.pc), self.nt, stream_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"q4_target_host_ar_nt_launch rc={rc} n={n_eff}")
        self.calls += 1

    def _validate_n(self, n: int) -> None:
        if n <= 0 or n > 8192 or (n & 1):
            raise ValueError(f"Host AR unsupported n={n}")
        if n > self.M * 2048:
            raise ValueError(f"Host AR n={n} exceeds configured M*2048={self.M*2048}")

    def epoch_host(self) -> int:
        ptr = ctypes.cast(self._flags_ptr + (self.rank * 64 + 60) * 4, ctypes.POINTER(ctypes.c_int))
        return int(ptr[0])

    def flags_host(self):
        out = []
        for slot in (0, 1):
            ptr = ctypes.cast(self._flags_ptr + (self.rank * 64 + slot * 32) * 4, ctypes.POINTER(ctypes.c_int))
            out.append(int(ptr[0]))
        return out

    def stats(self) -> Dict:
        return {
            "backend": "hostar",
            "calls": self.calls,
            "n": self.n,
            "nt": self.nt,
            "peer_enabled": int(self.pc.enabled),
        }


def make_comm(kind: str, rank: int, M: int, libs: Dict, *, nt: int = 1024, shm_name: Optional[str] = None):
    if kind == "rccl":
        return RcclComm()
    if kind == "hostar":
        return HostArComm(rank, M, libs["target"], nt=nt, shm_name=shm_name)
    raise ValueError(f"unknown TP comm backend {kind!r}")