"""Dual-card RCCL collective probe. Run as two separate processes.

Isolated on purpose: a collective that hangs must be killable by the parent's
timeout without leaving a wedged CUDA context in the acceptance runner.
"""
from __future__ import annotations

import argparse
import json
import os

import torch
import torch.distributed as dist

SIZES_MB = (1, 64, 256)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world-size", type=int, default=2)
    ap.add_argument("--addr", default="127.0.0.1:29511")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    res = {"rank": a.rank, "world_size": a.world_size}
    try:
        torch.cuda.set_device(a.rank)
        res["device"] = torch.cuda.get_device_name(a.rank)
        res["arch"] = str(torch.cuda.get_device_properties(a.rank).gcnArchName)

        dist.init_process_group(
            "nccl", init_method=f"tcp://{a.addr}",
            rank=a.rank, world_size=a.world_size)
        res["backend"] = dist.get_backend()
        res["nccl_version"] = ".".join(str(x) for x in torch.cuda.nccl.version())

        dev = torch.device(f"cuda:{a.rank}")
        res["sizes"] = {}
        for mb in SIZES_MB:
            n = mb * 1024 * 1024 // 4
            t = torch.ones(n, dtype=torch.float32, device=dev)
            for _ in range(3):
                dist.all_reduce(t)
            torch.cuda.synchronize()
            dist.barrier()
            samples = []
            for _ in range(10):
                s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                s.record()
                dist.all_reduce(t)
                e.record()
                torch.cuda.synchronize()
                samples.append(s.elapsed_time(e))
            samples.sort()
            ms = samples[len(samples) // 2]
            algo_bw = (2 * (a.world_size - 1) / a.world_size) * n * 4
            res["sizes"][f"{mb}MB"] = {
                "median_ms": round(ms, 4),
                "bus_gbps": round(algo_bw / (ms * 1e6), 2),
            }
            del t

        # correctness: every rank must see all ranks' values
        x = torch.full((8,), float(a.rank + 1), device=dev)
        gathered = [torch.zeros(8, device=dev) for _ in range(a.world_size)]
        dist.all_gather(gathered, x)
        got = [int(g[0].item()) for g in gathered]
        res["all_gather"] = got
        res["all_gather_ok"] = got == list(range(1, a.world_size + 1))

        # reduction correctness: sum over ranks must match exactly
        y = torch.ones(1024, dtype=torch.float32, device=dev) * float(a.rank + 1)
        dist.all_reduce(y)
        expect = float(sum(range(1, a.world_size + 1)))
        res["all_reduce_ok"] = bool(torch.allclose(
            y, torch.full_like(y, expect), atol=1e-5))

        dist.barrier()
        dist.destroy_process_group()
        res["status"] = "ok"
    except Exception as e:
        import traceback
        res["status"] = "error"
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()[-2000:]

    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({"rank": a.rank, "status": res.get("status")}))


if __name__ == "__main__":
    main()
