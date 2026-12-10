"""Worker-side initialisation: distributed env + tensor-parallel group.

vLLM 0.32 asserts that a VllmConfig is installed in context before the
parallel-state helpers run, so the config is built through the public
EngineArgs path rather than hand-constructed. No weights are loaded here; that
is G8, which keeps a failure here unambiguous.

A05: the explicit worker-entry bootstrap runs here, before torch/vllm are
imported, so the stage hook is in place when the vllm target modules load.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from acceptance.g0g9 import instrument  # noqa: E402

# Explicit entry injection; idempotent and a no-op when Q4_TRACE_DIR is unset.
instrument.bootstrap_install(source="worker_entry")

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world-size", type=int, default=2)
    ap.add_argument("--addr", default="127.0.0.1:29513")
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    res = {"rank": a.rank, "world_size": a.world_size}
    try:
        torch.cuda.set_device(a.rank)
        res["device"] = torch.cuda.get_device_name(a.rank)
        res["arch"] = str(torch.cuda.get_device_properties(a.rank).gcnArchName)

        import vllm
        from vllm.engine.arg_utils import EngineArgs
        from vllm.config import set_current_vllm_config

        res["vllm_version"] = getattr(vllm, "__version__", "unknown")

        ea = EngineArgs(
            model=a.model,
            tokenizer=a.model,
            tensor_parallel_size=a.world_size,
            dtype="float16",
            max_model_len=a.max_len,
            enforce_eager=True,
            gpu_memory_utilization=0.90,
            distributed_executor_backend="mp",
            disable_log_stats=True,
        )
        vc = ea.create_engine_config()
        res["config_built"] = True
        res["tp_from_config"] = int(vc.parallel_config.tensor_parallel_size)

        with set_current_vllm_config(vc):
            from vllm.distributed import (
                init_distributed_environment,
                initialize_model_parallel,
                get_tensor_model_parallel_world_size,
                get_tensor_model_parallel_rank,
                get_tp_group,
            )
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
            t = torch.full((16,), float(a.rank + 1), device=f"cuda:{a.rank}")
            reduced = tp.all_reduce(t)
            expect = float(sum(range(1, a.world_size + 1)))
            res["tp_all_reduce_ok"] = bool(torch.allclose(
                reduced.float(), torch.full_like(reduced.float(), expect), atol=1e-5))
            res["tp_all_reduce_value"] = float(reduced[0].item())

        ok = (res.get("tp_size") == a.world_size
              and res.get("tp_rank") == a.rank
              and res.get("dist_initialized")
              and res.get("tp_all_reduce_ok"))
        res["status"] = "ok" if ok else "mismatch"
    except Exception as e:
        res["status"] = "error"
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()[-3000:]

    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({"rank": a.rank, "status": res.get("status")}))


if __name__ == "__main__":
    main()
