"""Worker-side initialisation: distributed env + tensor-parallel group.

This is the layer vLLM's Worker calls before it touches weights, so proving it
here separates "the process can join a TP group" from "the model loads", which
is what G8 is for. Uses vLLM's public parallel_state entry points, which have
been stable across the 0.x line.
"""
from __future__ import annotations

import argparse
import json
import os

import torch
import torch.distributed as dist


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world-size", type=int, default=2)
    ap.add_argument("--addr", default="127.0.0.1:29513")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    res = {"rank": a.rank, "world_size": a.world_size}
    try:
        torch.cuda.set_device(a.rank)
        res["device"] = torch.cuda.get_device_name(a.rank)

        from vllm.distributed import (
            init_distributed_environment,
            initialize_model_parallel,
            get_tensor_model_parallel_world_size,
            get_tensor_model_parallel_rank,
            get_tp_group,
        )
        import vllm
        res["vllm_version"] = getattr(vllm, "__version__", "unknown")

        init_distributed_environment(
            world_size=a.world_size,
            rank=a.rank,
            distributed_init_method=f"tcp://{a.addr}",
            local_rank=a.rank,
            backend="nccl",
        )
        res["dist_initialized"] = dist.is_initialized()

        initialize_model_parallel(tensor_model_parallel_size=a.world_size)
        res["tp_size"] = get_tensor_model_parallel_world_size()
        res["tp_rank"] = get_tensor_model_parallel_rank()

        tp = get_tp_group()
        # the group must agree on membership and carry a working all_reduce
        t = torch.full((16,), float(a.rank + 1), device=f"cuda:{a.rank}")
        reduced = tp.all_reduce(t)
        expect = float(sum(range(1, a.world_size + 1)))
        res["tp_all_reduce_ok"] = bool(torch.allclose(
            reduced.float(), torch.full_like(reduced.float(), expect), atol=1e-5))
        res["tp_all_reduce_value"] = float(reduced[0].item())

        ok = (res["tp_size"] == a.world_size
              and res["tp_rank"] == a.rank
              and res["dist_initialized"]
              and res["tp_all_reduce_ok"])
        res["status"] = "ok" if ok else "mismatch"
    except Exception as e:
        import traceback
        res["status"] = "error"
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()[-3000:]

    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({"rank": a.rank, "status": res.get("status")}))


if __name__ == "__main__":
    main()
