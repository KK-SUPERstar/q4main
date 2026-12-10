"""Load the real model at TP2 and run one decoder layer, with stage evidence.

Two things changed from the first version, both because of what the last G8
run could not tell us:

  * Serving parameters now come from serve_config, which is pinned to the
    verified launch_tp2_now.sh. This file used to hardcode float16 and 0.90.
    float16 makes Qwen4Exp QSA raise NotImplementedError and 0.90 is below the
    verified admission threshold, so the probe was failing for reasons of its
    own making.
  * Every phase writes a CrashGuard snapshot before it starts and after it
    ends, and SIGTERM/SIGINT write one final snapshot. A phase that breaks is
    named instead of being inferred from a single line of engine noise.

The worker-side instrument (determine_available_memory -> profile_run ->
_dummy_run) is activated by the caller through Q4_TRACE_DIR; this process does
not need to know whether it is on.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from acceptance.g0g9 import gpu_gate, instrument, serve_config  # noqa: E402
from acceptance.g0g9.crash_guard import CrashGuard  # noqa: E402


class Refused(RuntimeError):
    """Admission said no. Not a crash: a decision, with reasons attached."""


def dig(root, paths):
    for p in paths:
        obj = root
        ok = True
        for part in p.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok:
            return obj, p
    return None, None


MODEL_PATHS = [
    "llm_engine.model_executor.driver_worker.model_runner.model",
    "llm_engine.model_executor.driver_worker.worker.model_runner.model",
    "llm_engine.model_executor.driver_worker.model",
    "engine_core.model_executor.driver_worker.model_runner.model",
]


def _write(out, payload):
    with open(out, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=serve_config.TP)
    ap.add_argument("--max-len", type=int, default=serve_config.MAX_MODEL_LEN)
    ap.add_argument("--port", type=int, default=gpu_gate.DEFAULT_PORT)
    ap.add_argument("--out", required=True)
    ap.add_argument("--snapshot", default=None)
    ap.add_argument("--skip-admission", action="store_true",
                    help="test hook: skip the gate, never used on a card")
    a = ap.parse_args()

    snap = a.snapshot or (a.out + ".snapshot.json")
    guard = CrashGuard(snap, extra={"model": a.model, "tp": a.tp}).install()

    res = {
        "model": a.model,
        "tp": a.tp,
        "snapshot": snap,
        "dtype": serve_config.DTYPE,
        "gpu_memory_utilization": serve_config.GPU_MEMORY_UTILIZATION,
        "max_model_len": serve_config.MAX_MODEL_LEN,
        "engram_config": dict(serve_config.ENGRAM_CONFIG),
        # The gate's requirement is recorded before anything can touch it, so
        # a report can always be checked against what was actually asked for.
        "required_free_gib_ref": serve_config.required_free_gib(63.98),
        "utilization_lowered": False,
    }

    res["env_applied"] = serve_config.apply_env(os.environ)

    t_all = time.time()
    status = "error"
    try:
        with instrument.stage(guard, "PREFLIGHT"):
            import torch
            import vllm
            res["vllm_version"] = getattr(vllm, "__version__", "unknown")
            res["torch_version"] = getattr(torch, "__version__", "unknown")
            res["device_count"] = torch.cuda.device_count()

        if not a.skip_admission:
            with instrument.stage(guard, "ADMISSION"):
                adm = gpu_gate.check(port=a.port)
                res["admission"] = adm.as_dict()
                if not adm.ok:
                    raise Refused("; ".join(adm.failures))

        with instrument.stage(guard, "CONFIG"):
            kwargs = serve_config.engine_kwargs(a.model)
            kwargs["tensor_parallel_size"] = a.tp
            kwargs["max_model_len"] = a.max_len
            res["engine_kwargs"] = {k: v for k, v in kwargs.items()
                                    if k != "tokenizer"}

        with instrument.stage(guard, "LLM_INIT"):
            from vllm import LLM
            t_load = time.time()
            llm = LLM(**kwargs)
            res["load_s"] = round(time.time() - t_load, 2)
            res["loaded"] = True

        with instrument.stage(guard, "MODEL_DIG"):
            model, used_path = dig(llm, MODEL_PATHS)
            res["model_path_used"] = used_path
            if model is None:
                res["tried_paths"] = MODEL_PATHS
                raise RuntimeError("model object not reachable via known paths")

            layers = None
            for lp in ("model.layers", "layers", "language_model.model.layers"):
                cand = model
                for part in lp.split("."):
                    cand = getattr(cand, part, None)
                    if cand is None:
                        break
                if cand is not None:
                    layers = cand
                    res["layers_path"] = lp
                    break
            if layers is None:
                raise RuntimeError("decoder layers not reachable")

            res["num_layers"] = len(layers)
            layer = layers[0]
            res["layer_class"] = type(layer).__name__

            config = getattr(model, "config", None)
            hidden_size = int(getattr(config, "hidden_size", 0) or 0)
            if hidden_size <= 0:
                raise RuntimeError("hidden_size unavailable from model.config")
            res["hidden_size"] = hidden_size

        with instrument.stage(guard, "LAYER_FORWARD"):
            import torch
            dev = "cuda:0"
            pos = torch.zeros(1, dtype=torch.long, device=dev)
            hid = torch.randn(1, hidden_size, dtype=torch.bfloat16,
                              device=dev) * 0.02
            t_layer = time.time()
            mode = None
            try:
                with torch.no_grad():
                    out = layer(pos, hid, None)
                first = out[0] if isinstance(out, tuple) else out
                mode = "full"
            except Exception as e_full:
                res["full_forward_error"] = f"{type(e_full).__name__}: {e_full}"
                mlp = getattr(layer, "mlp", None)
                if mlp is None:
                    raise
                with torch.no_grad():
                    out = mlp(hid)
                first = out[0] if isinstance(out, tuple) else out
                mode = "mlp"
            res["layer_mode"] = mode
            res["layer_out_shape"] = list(first.shape)
            res["layer_finite"] = bool(torch.isfinite(first).all().item())
            res["layer_ms"] = round((time.time() - t_layer) * 1000, 3)
            torch.cuda.synchronize()

        with instrument.stage(guard, "MEMORY"):
            import torch
            mem = []
            for i in range(torch.cuda.device_count()):
                free, total = torch.cuda.mem_get_info(i)
                mem.append({"device": i,
                            "free_gib": round(free / 2**30, 2),
                            "total_gib": round(total / 2**30, 2)})
            res["memory"] = mem

        status = "ok" if res.get("layer_finite") else "non_finite"
    except Refused as e:
        status = "refused"
        res["reason"] = str(e)
    except BaseException as e:
        status = "error"
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()[-4000:]
    finally:
        res["status"] = status
        res["elapsed_s"] = round(time.time() - t_all, 2)
        res.setdefault("loaded", False)
        guard.note("status", status)
        guard.note("elapsed_s", res["elapsed_s"])
        _write(a.out, res)

    summary = guard.summary()
    print(json.dumps({"status": status,
                      "loaded": res.get("loaded"),
                      "load_s": res.get("load_s"),
                      "failed_stage": summary.get("failed_stage"),
                      "completed_stages": summary.get("completed_stages")},
                     ensure_ascii=False))
    return 0 if status == "ok" else (3 if status == "refused" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
