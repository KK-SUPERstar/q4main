"""Measure isolated HC HIP kernels in a repeated CUDA graph on gfx936."""
from __future__ import annotations

import argparse
import ctypes
import json
import math
from pathlib import Path

import torch


def measure(label: str, launch, repeats: int = 20, replays: int = 30) -> dict:
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repeats):
            launch()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return {"kernel": label, "us_per_call": round(
        start.elapsed_time(end) * 1000 / (repeats * replays), 3),
        "calls": repeats * replays}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    lib = ctypes.CDLL(str(args.library.resolve()))
    assert lib.q4_hc_candidate_abi_version() == 2
    down = lib.q4_hc_gemv_down_silu
    down.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    down.restype = ctypes.c_int
    up = lib.q4_hc_up_gate_mix
    up.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    up.restype = ctypes.c_int

    torch.manual_seed(123)
    x = torch.randn(1, 8192, device="cuda", dtype=torch.bfloat16)
    wd = (torch.randn(272, 8192, device="cuda") / math.sqrt(8192)).to(torch.bfloat16).t().contiguous()
    wu = (torch.randn(8192, 256, device="cuda") / 16).to(torch.bfloat16).t().contiguous()
    lora = torch.randn(1, 256, device="cuda", dtype=torch.bfloat16)
    y_down = torch.empty(1, 272, device="cuda", dtype=torch.bfloat16)
    y_up = torch.empty(1, 2048, device="cuda", dtype=torch.bfloat16)
    def launch_down() -> None:
        st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        rc = down(x.data_ptr(), wd.data_ptr(), y_down.data_ptr(), 1, 8192, 272, st)
        if rc:
            raise RuntimeError(f"down rc={rc}")

    def launch_up() -> None:
        st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        rc = up(lora.data_ptr(), wu.data_ptr(), x.data_ptr(), y_up.data_ptr(),
                1, 256, 4, 2048, st)
        if rc:
            raise RuntimeError(f"up rc={rc}")

    print(json.dumps([measure("hc_down", launch_down),
                      measure("hc_up_mix", launch_up)]), flush=True)


if __name__ == "__main__":
    main()
