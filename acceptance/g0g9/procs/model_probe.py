"""Load the real model at TP2 and run one decoder layer.

Locating the model object goes through a list of candidate attribute paths
rather than a single hardcoded one, because the executor wrapper differs
between vLLM builds. If every path misses, the stage fails with the paths it
tried - that is a usable diagnosis; a guess would not be.

The layer forward is attempted in two modes and the mode used is recorded:
  full : layer(positions, hidden, residual) - the real decoder block
  mlp  : the block's own MLP submodule, when attention metadata is unavailable
A pass on 'mlp' still yields something concrete, but the report says so.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    res = {"model": a.model, "tp": a.tp}
    t_load = time.time()
    try:
        import torch
        from vllm import LLM
        import vllm

        res["vllm_version"] = getattr(vllm, "__version__", "unknown")
        res["device_count"] = torch.cuda.device_count()
        if res["device_count"] < a.tp:
            raise RuntimeError(
                f"only {res['device_count']} device(s), need {a.tp}")

        llm = LLM(
            model=a.model,
            tokenizer=a.model,
            tensor_parallel_size=a.tp,
            dtype="float16",
            enforce_eager=True,
            max_model_len=a.max_len,
            gpu_memory_utilization=0.90,
            distributed_executor_backend="mp",
            disable_log_stats=True,
        )
        res["load_s"] = round(time.time() - t_load, 2)
        res["loaded"] = True

        model, used_path = dig(llm, MODEL_PATHS)
        res["model_path_used"] = used_path
        if model is None:
            res["status"] = "model_not_found"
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
            res["status"] = "layers_not_found"
            raise RuntimeError("decoder layers not reachable")

        res["num_layers"] = len(layers)
        layer = layers[0]
        res["layer_class"] = type(layer).__name__

        config = getattr(model, "config", None)
        hidden_size = int(getattr(config, "hidden_size", 0) or 0)
        if hidden_size <= 0:
            raise RuntimeError("hidden_size unavailable from model.config")
        res["hidden_size"] = hidden_size

        dev = "cuda:0"
        pos = torch.zeros(1, dtype=torch.long, device=dev)
        hid = (torch.randn(1, hidden_size, dtype=torch.float16, device=dev) * 0.02)

        t_layer = time.time()
        mode = None
        try:
            with torch.no_grad():
                out = layer(pos, hid, None)
            if isinstance(out, tuple):
                first = out[0]
            else:
                first = out
            mode = "full"
            res["layer_out_shape"] = list(first.shape)
            res["layer_finite"] = bool(torch.isfinite(first).all().item())
        except Exception as e_full:
            res["full_forward_error"] = f"{type(e_full).__name__}: {e_full}"
            mlp = getattr(layer, "mlp", None)
            if mlp is None:
                raise
            with torch.no_grad():
                out = mlp(hid)
            first = out[0] if isinstance(out, tuple) else out
            mode = "mlp"
            res["layer_out_shape"] = list(first.shape)
            res["layer_finite"] = bool(torch.isfinite(first).all().item())

        res["layer_mode"] = mode
        res["layer_ms"] = round((time.time() - t_layer) * 1000, 3)
        torch.cuda.synchronize()

        mem = []
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            mem.append({"device": i, "free_gib": round(free / 2**30, 2),
                        "total_gib": round(total / 2**30, 2)})
        res["memory"] = mem

        res["status"] = "ok" if res.get("layer_finite") else "non_finite"
    except Exception as e:
        res["status"] = "error"
        res["loaded"] = res.get("loaded", False)
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()[-4000:]
        res.setdefault("load_s", round(time.time() - t_load, 2))

    with open(a.out, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps({"status": res.get("status"),
                      "loaded": res.get("loaded"),
                      "load_s": res.get("load_s")}))


if __name__ == "__main__":
    main()
