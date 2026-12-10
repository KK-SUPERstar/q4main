"""Authoritative serving parameters, taken from launch_tp2_now.sh.

The acceptance suite must not invent its own serving configuration. This
project already has one that was verified end-to-end on gfx936 — /v1/models
200, 64 SSE chunks, six consecutive 200s, cold-start decode 1.96 tok/s. Any
deviation here is a regression, not an experiment.

Source of truth: /public/home/ac9nhstknb/qwen4_vllm/launch_tp2_now.sh
Last verified 2026-12-09 on gfx936 x2.
"""
from __future__ import annotations

TP = 2

# Qwen4Exp QSA raises NotImplementedError unless the model runs in BF16:
#   qwen4_exp/nvidia/qsa.py: if model_config.dtype != torch.bfloat16: raise
DTYPE = "bfloat16"

MAX_MODEL_LEN = 4096
GPU_MEMORY_UTILIZATION = 0.95
ENFORCE_EAGER = True

# HCU exposes no get_cuda_view_from_cpu_tensor, so vllm_fl reports UVA as
# unavailable and the pinned-host PLE table cannot be used. The device-resident
# table costs 13 shards x 152.6 MiB = 1.83 GiB, about 0.9 GiB per card at TP2.
ENGRAM_CONFIG = {"cpu_offload": False}

# Must be in os.environ before vllm is imported: these are read at module scope.
ENV = {
    # gfx936: RCCL all_reduce hangs without fine-grained PCIe mapping.
    "HSA_FORCE_FINE_GRAIN_PCIE": "1",
    # The engine starts workers through spawn, which is what was verified.
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    # Without these the MoE path falls back to the reference implementation,
    # which is roughly 750x slower than the native kernel in G4 measurements.
    "QWEN4_MOE_FAST": "1",
    "QWEN4_MOE_TRITON": "1",
    "QWEN4_MOE_PROF": "0",
    "QWEN4_MOE_VERIFY": "1",
    "QWEN4_MOE_FAST_MAX_TOKENS": "4",
    # Spawned workers die silently otherwise: without this a fault in
    # profile_run leaves only "WorkerProc initialization failed".
    "PYTHONFAULTHANDLER": "1",
}


def required_free_gib(total_gib: float) -> float:
    """VRAM that must be free on each card before startup is allowed.

    This is the admission threshold, not a target to negotiate with. If a card
    cannot meet it, startup is refused and the shortfall is reported; lowering
    the utilization to fit would hide a dirty card or a foreign process.

    Computed the way vLLM computes it - in bytes, ceiling the product - because
    the engine refuses on `free_bytes < ceil(total_bytes * util)`. Rounding in
    GiB here would let the gate say "admitted" on a card the engine then
    rejects, and the launch would fail after the expensive part had run.
    """
    import math

    total_bytes = int(round(total_gib * 2 ** 30))
    return math.ceil(total_bytes * GPU_MEMORY_UTILIZATION) / 2 ** 30


def apply_env(environ) -> list:
    """Set the serving environment. Returns the keys actually changed."""
    changed = []
    for k, v in ENV.items():
        if environ.get(k) != v:
            environ[k] = v
            changed.append(k)
    # QWEN4_PROF must be absent, not "0": the script unsets it explicitly.
    if "QWEN4_PROF" in environ:
        del environ["QWEN4_PROF"]
        changed.append("QWEN4_PROF(unset)")
    return changed


def engine_kwargs(model: str) -> dict:
    """Keyword arguments for vLLM's LLM(), matching the verified script."""
    return dict(
        model=model,
        tokenizer=model,
        tensor_parallel_size=TP,
        dtype=DTYPE,
        enforce_eager=ENFORCE_EAGER,
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        distributed_executor_backend="mp",
        disable_log_stats=True,
        engram_config=dict(ENGRAM_CONFIG),
    )


def serve_argv(model: str, port: int) -> list:
    """argv for `python -m vllm.entrypoints.openai.api_server`, same settings."""
    return [
        "--model", model,
        "--served-model-name", "qwen4",
        "--tensor-parallel-size", str(TP),
        "--dtype", DTYPE,
        "--max-model-len", str(MAX_MODEL_LEN),
        "--gpu-memory-utilization", str(GPU_MEMORY_UTILIZATION),
        "--enforce-eager",
        "--port", str(port),
        "--host", "127.0.0.1",
    ]


def site_packages(home: str) -> str:
    """First existing site-packages for the q4 interpreter, or "".

    Probed rather than assumed: the same repository is used from a login node
    and from inside the card container, and the two do not always agree on
    where the environment lives.
    """
    import os

    candidates = [
        os.path.join(home, "qwen4_vllm", "venv310", "lib",
                     "python3.10", "site-packages"),
        os.path.join(home, "q4main", "venv310", "lib",
                     "python3.10", "site-packages"),
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c
    return ""
