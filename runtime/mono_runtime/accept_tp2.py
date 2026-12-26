#!/usr/bin/env python3
"""Dual-rank TP2 acceptance for Q4 Mono Runtime v1.

Runs in two independent processes (RANK=0/1, HIP_VISIBLE_DEVICES=0/1) alongside
the untouched production service. Validates unified runtime execution, Host AR
stress/epoch/double-buffer/multi-Graph switching, optional QSA HC->prepare fusion,
Head Argmax same-Graph coexistence, and records an integrated Graph timing ledger.
All timings are independent-runtime Graph numbers, not end-to-end TPS claims.
"""
from __future__ import annotations

import ctypes
import dataclasses
import gc as py_gc
import json
import os
from pathlib import Path
import sys
import time
import traceback

RUNTIME_ROOT = Path(__file__).resolve().parents[1]
if str(RUNTIME_ROOT) not in sys.path:
    sys.path.insert(0, str(RUNTIME_ROOT))

import torch
import torch.distributed as dist

from mono_runtime.comm import HostArComm, RcclComm, stream_ptr
from mono_runtime.config import MonoRuntimeConfig, validate_config, validate_warnings
from mono_runtime.dispatch import validate_dispatch_table
from mono_runtime.graph import GraphManager
from mono_runtime.integrations import load_head_module, validate_frozen_integrations
from mono_runtime.libs import default_build_dir, load_libs
from mono_runtime.manifest import build_manifest, write_manifest
from mono_runtime.runtime import MonoTargetRuntime
from mono_runtime.weights import WeightBinder

RANK = int(os.environ["RANK"])
WORLD = 2
DEV = torch.device("cuda:0")
CFG = MonoRuntimeConfig.from_env()
if not CFG.runtime_enabled:
    raise RuntimeError("accept_tp2.py requires Q4_MONO_RUNTIME=1")
ERRORS = validate_config(CFG)
if ERRORS:
    raise RuntimeError("; ".join(ERRORS))
WARNINGS = validate_warnings(CFG)
if not CFG.shm_name:
    CFG.shm_name = "q4rtv1_" + os.environ.get("MASTER_PORT", "29655")

OUT_DIR = Path(os.environ.get("Q4_MONO_OUT", "/root/q4-release/evidence/20261226_mono_runtime_v1/evidence"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR = os.environ.get("Q4_MONO_MODEL_DIR", "/root/q4-release/q4home/qwen4_vllm/model_qwen4_exp")

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", os.environ.get("Q4_MONO_PORT", "29655"))
torch.cuda.set_device(0)
dist.init_process_group("nccl", rank=RANK, world_size=WORLD)

LOG = lambda *a: print(f"[r{RANK}]", *a, flush=True)


def stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    ai = a.contiguous().view(torch.int16)
    bi = b.contiguous().view(torch.int16)
    neq = int((ai != bi).sum().item())
    return {
        "neq": neq,
        "numel": int(a.numel()),
        "max_abs": float((a.float() - b.float()).abs().max().item()),
    }


def cmp_outputs(a: dict, b: dict) -> dict:
    return {k: stats(a[k], b[k]) for k in a}


def all_exact(diff: dict) -> bool:
    return all(v["neq"] == 0 for v in diff.values())


def wait_all() -> None:
    torch.cuda.synchronize()
    dist.barrier()


L = load_libs(default_build_dir())
LOG("native libs", json.dumps(L["_paths"]))
CFG_DICT = CFG.to_dict()
RESULT = {
    "rank": RANK,
    "runtime_version": "q4-mono-runtime-v1",
    "config": CFG_DICT,
    "config_warnings": WARNINGS,
    "quick": CFG.quick,
    "weights_policy": CFG.weight_policy,
}

# Shared Host AR comm for candidate/fused/alt graphs (one /dev/shm epoch domain).
hostar_comm = None
if CFG.tp_comm == "hostar":
    hostar_comm = HostArComm(RANK, CFG.m, L["target"], nt=CFG.host_ar_nt, shm_name=CFG.shm_name)
    wait_all()
    LOG("hostar comm ready", json.dumps(hostar_comm.stats()))

t_load = time.time()
weights = WeightBinder(MODEL_DIR, RANK, DEV, tp=WORLD, policy=CFG.weight_policy)

# Pre-bind kinds needed by schedule so binding time is outside runtime comparisons.
for idx in (range(CFG.layers) if not CFG.layer_indices else [int(x) for x in CFG.layer_indices.split(",")]):
    weights.bundle_for_layer(idx)
    if weights.policy == "reuse_by_kind":
        break
wait_all()
LOG(f"weights ready t={time.time()-t_load:.1f}s mem={torch.cuda.memory_allocated()/2**30:.2f}GiB free={torch.cuda.mem_get_info()[0]/2**20:.0f}MiB")

base_cfg = dataclasses.replace(CFG, tp_comm="rccl", qsa_hc_prep_fused=False)
rt_base = MonoTargetRuntime(
    base_cfg, rank=RANK, world=WORLD, model_dir=MODEL_DIR, libs=L,
    weight_binder=weights, tp_comm="rccl", comm=RcclComm(), label="base_rccl",
)
cand_cfg = dataclasses.replace(CFG, tp_comm="hostar", qsa_hc_prep_fused=False)
rt_cand = MonoTargetRuntime(
    cand_cfg, rank=RANK, world=WORLD, model_dir=MODEL_DIR, libs=L,
    weight_binder=weights, tp_comm="hostar", comm=hostar_comm, label="cand_hostar",
)
alt_cfg = dataclasses.replace(cand_cfg)
rt_alt = MonoTargetRuntime(
    alt_cfg, rank=RANK, world=WORLD, model_dir=MODEL_DIR, libs=L,
    weight_binder=weights, layer_indices=[0], tp_comm="hostar", comm=hostar_comm, label="alt_single",
)
torch.manual_seed(880 + RANK)
rt_alt.override_inputs(
    (torch.randn(CFG.m, 8192, device=DEV) * 0.3).to(torch.bfloat16),
    (torch.randn(CFG.m, 2048, device=DEV) * 0.3).to(torch.bfloat16),
    (torch.randn(CFG.m, 4, device=DEV) * 0.1).to(torch.bfloat16),
)
wait_all()
LOG(f"runtimes built mem={torch.cuda.memory_allocated()/2**30:.2f}GiB free={torch.cuda.mem_get_info()[0]/2**20:.0f}MiB")

RESULT["weights_inventory"] = weights.inventory()
RESULT["buffers_inventory"] = rt_cand.buffers.inventory(rt_cand.layers)
RESULT["launch_plan"] = {
    "base_rccl": rt_base.static_launch_plan(),
    "candidate_hostar": rt_cand.static_launch_plan(),
}

# ---- 1. eager exactness (40 layers, real shared weights) ----
rt_base.reset(); rt_cand.reset(); wait_all()
rt_base.launch(); wait_all()
ob = rt_base.outputs()
rt_base.reset(); rt_cand.reset(); wait_all()
rt_cand.launch(); wait_all()
oc = rt_cand.outputs()
eager_diff = cmp_outputs(ob, oc)
g0 = torch.empty_like(oc["prev_mlp"]); g1 = torch.empty_like(oc["prev_mlp"])
dist.all_gather([g0, g1], oc["prev_mlp"])
RESULT["eager"] = {
    "corr": eager_diff,
    "rank_equal_mlp": bool(torch.equal(g0, g1)),
    "stage_counts": rt_cand.dispatcher.stages.snapshot(),
}
LOG("eager_corr", json.dumps(eager_diff), "rank_equal_mlp", RESULT["eager"]["rank_equal_mlp"])

# ---- 2. CUDA Graph capture: baseline RCCL, candidate Host AR, alt single layer ----
gm = GraphManager(distributed=True)
rt_base.reset(); rt_cand.reset(); wait_all()
g_base = gm.capture("base_40", rt_base.launch)
rt_base.reset(); rt_cand.reset(); wait_all()
g_cand = gm.capture("cand_40_hostar_nofuse", rt_cand.launch)
rt_alt.reset(); wait_all()
g_alt = gm.capture("alt_single_hostar", rt_alt.launch)
RESULT["graph_capture"] = {"baseline": True, "candidate": True, "alt_single": True}
LOG("graph capture ok: baseline,candidate,alt")

# ---- 3. Graph exactness over exact_steps ----
rt_base.reset(); wait_all()
base_steps = []
for _ in range(CFG.exact_steps):
    g_base.replay(); wait_all()
    base_steps.append(rt_base.outputs())
rt_cand.reset(); wait_all()
e0 = hostar_comm.epoch_host()
cand_steps = []
for _ in range(CFG.exact_steps):
    g_cand.replay(); wait_all()
    cand_steps.append(rt_cand.outputs())
e1 = hostar_comm.epoch_host()
graph_diff = [cmp_outputs(base_steps[i], cand_steps[i]) for i in range(CFG.exact_steps)]
RESULT["graph_exact"] = {
    "steps": CFG.exact_steps,
    "all_exact": all(all_exact(d) for d in graph_diff),
    "step0": graph_diff[0],
    "step_last": graph_diff[-1],
    "epoch_delta": e1 - e0,
    "expected_delta": CFG.exact_steps * 2 * len(rt_cand.layers),
}
lh = cand_steps[-1]["hidden"].float()
RESULT["state_mag"] = {
    "abs_max": float(lh.abs().max().item()),
    "mean": float(lh.mean().item()),
    "finite": bool(torch.isfinite(lh).all().item()),
}
LOG("graph_exact", "all_exact", RESULT["graph_exact"]["all_exact"],
    "epoch_delta", e1 - e0, "expected", RESULT["graph_exact"]["expected_delta"])

# ---- 4. multi-Graph switching: 40-layer candidate interleaved with single-layer graph ----
rt_base.reset(); rt_cand.reset(); rt_alt.reset(); wait_all()
b3 = []
for _ in range(CFG.swift_switch_steps):
    g_base.replay(); wait_all(); b3.append(rt_base.outputs())
rt_cand.reset(); rt_alt.reset(); wait_all()
e0 = hostar_comm.epoch_host()
sw = []
for step in range(CFG.swift_switch_steps):
    g_cand.replay(); wait_all(); sw.append(rt_cand.outputs())
    if step < CFG.swift_switch_steps - 1:
        g_alt.replay(); wait_all()
e1 = hostar_comm.epoch_host()
sw_diff = [cmp_outputs(b3[i], sw[i]) for i in range(CFG.swift_switch_steps)]
RESULT["graph_switch"] = {
    "exact": all(all_exact(d) for d in sw_diff),
    "steps": CFG.swift_switch_steps,
    "epoch_delta": e1 - e0,
    "expected_delta": CFG.swift_switch_steps * 2 * len(rt_cand.layers) + (CFG.swift_switch_steps - 1) * 2,
}
LOG("graph_switch", "exact", RESULT["graph_switch"]["exact"],
    "epoch_delta", e1 - e0, "expected", RESULT["graph_switch"]["expected_delta"])

# ---- 5. lockstep long exact stress vs RCCL baseline ----
rt_base.reset(); rt_cand.reset(); wait_all()
long_ok = True
first_bad = None
last = None
for step in range(CFG.stress_reps):
    g_base.replay(); wait_all(); ob_s = rt_base.outputs()
    g_cand.replay(); wait_all(); oc_s = rt_cand.outputs()
    d = cmp_outputs(ob_s, oc_s)
    if not all_exact(d):
        long_ok = False
        if first_bad is None:
            first_bad = {"step": step, "diff": d}
    last = d
RESULT["stress_exact_long"] = {
    "steps": CFG.stress_reps,
    "all_exact": long_ok,
    "first_bad": first_bad,
    "last": last,
    "hostar_calls_per_chain_step": 2 * len(rt_cand.layers),
}
LOG("stress_exact_long", "steps", CFG.stress_reps, "all_exact", long_ok)

# ---- 6. consecutive candidate replays + epoch/double-buffer flags ----
rt_cand.reset(); wait_all()
e0 = hostar_comm.epoch_host()
t0 = time.time()
for _ in range(CFG.stress_reps):
    g_cand.replay()
wait_all()
e1 = hostar_comm.epoch_host()
flags = hostar_comm.flags_host()
so = rt_cand.outputs()
expected_delta = CFG.stress_reps * 2 * len(rt_cand.layers)
expected_flags = [e1 if (e1 & 1) == 0 else e1 - 1, e1 - 1 if (e1 & 1) == 0 else e1]
RESULT["stress_replay"] = {
    "reps": CFG.stress_reps,
    "elapsed_ms": (time.time() - t0) * 1000.0,
    "epoch_delta": e1 - e0,
    "expected_delta": expected_delta,
    "flags": flags,
    "flags_expected": expected_flags,
    "flags_match": flags == expected_flags,
    "finite": bool(all(torch.isfinite(v.float()).all().item() for v in so.values())),
    "state_abs_max": float(so["hidden"].float().abs().max().item()),
}
LOG("stress_replay", json.dumps(RESULT["stress_replay"]))

# ---- 7. integrated Graph timing: baseline vs Host AR no-fuse ----
rt_cand.reset(); wait_all()
cand_nofuse_us = gm.time_us("cand_40_hostar_nofuse", CFG.time_reps)
rt_base.reset(); wait_all()
base_us = gm.time_us("base_40", CFG.time_reps)
LOG(f"timing base={base_us:.1f}us hostar_nofuse={cand_nofuse_us:.1f}us delta={base_us-cand_nofuse_us:.1f}us")
RESULT["timing_core"] = {
    "baseline_rccl_us": base_us,
    "candidate_hostar_nofuse_us": cand_nofuse_us,
    "hostar_net_us": base_us - cand_nofuse_us,
    "reps": CFG.time_reps,
}

# ---- 8. QSA HC->prepare cross-module fusion candidate (flag on) ----
fusion_cfg = dataclasses.replace(CFG, tp_comm="hostar", qsa_hc_prep_fused=True)
rt_fused = MonoTargetRuntime(
    fusion_cfg, rank=RANK, world=WORLD, model_dir=MODEL_DIR, libs=L,
    weight_binder=weights, tp_comm="hostar", comm=hostar_comm, label="cand_hostar_fused",
)
wait_all()
LOG(f"fused runtime built mem={torch.cuda.memory_allocated()/2**30:.2f}GiB free={torch.cuda.mem_get_info()[0]/2**20:.0f}MiB")
rt_fused.reset(); wait_all()
g_fused = gm.capture("cand_40_hostar_qsa_hc_prep_fused", rt_fused.launch)

# exact vs baseline graph and vs non-fused candidate graph, lockstep on fresh states
fusion_steps = min(CFG.exact_steps, 20)
rt_base.reset(); rt_fused.reset(); wait_all()
e0 = hostar_comm.epoch_host()
f_ok_base = True
f_first_bad = None
for step in range(fusion_steps):
    g_base.replay(); wait_all(); ob_f = rt_base.outputs()
    g_fused.replay(); wait_all(); of = rt_fused.outputs()
    d = cmp_outputs(ob_f, of)
    if not all_exact(d):
        f_ok_base = False
        if f_first_bad is None:
            f_first_bad = {"step": step, "diff": d}
e1 = hostar_comm.epoch_host()
rt_cand.reset(); rt_fused.reset(); wait_all()
f_ok_cand = True
for step in range(fusion_steps):
    g_cand.replay(); wait_all(); oc_f = rt_cand.outputs()
    g_fused.replay(); wait_all(); of = rt_fused.outputs()
    if not all_exact(cmp_outputs(oc_f, of)):
        f_ok_cand = False
RESULT["qsa_hc_prep_fusion"] = {
    "flag": "Q4_FUSE_QSA_HC_PREP",
    "steps": fusion_steps,
    "exact_vs_baseline": f_ok_base,
    "exact_vs_nofuse": f_ok_cand,
    "first_bad": f_first_bad,
    "epoch_delta_vs_baseline": e1 - e0,
    "expected_epoch_delta": fusion_steps * 2 * len(rt_fused.layers),
    "launch_plan": rt_fused.static_launch_plan(),
}
rt_fused.reset(); wait_all()
fused_us = gm.time_us("cand_40_hostar_qsa_hc_prep_fused", CFG.time_reps)
RESULT["timing_core"]["candidate_hostar_qsa_hc_prep_fused_us"] = fused_us
RESULT["timing_core"]["qsa_hc_prep_fusion_delta_us"] = cand_nofuse_us - fused_us
RESULT["timing_core"]["integrated_net_us"] = base_us - fused_us
LOG("qsa_fusion exact_base", f_ok_base, "exact_nofuse", f_ok_cand,
    f"fused={fused_us:.1f}us fusion_delta={cand_nofuse_us-fused_us:.1f}us integrated_net={base_us-fused_us:.1f}us")

# release baseline and fused workspaces before optional 508MB head weight load
gm.remove("base_40"); gm.remove("cand_40_hostar_qsa_hc_prep_fused")
g_base = None; g_fused = None
del rt_base, rt_fused
py_gc.collect(); torch.cuda.empty_cache(); wait_all()

# ---- 9. Head Argmax fused coexistence in the same CUDA Graph ----
if CFG.head_test:
    try:
        head_mod = load_head_module()
        head_w = weights.load_lm_head(RANK, DEV)
        wait_all()
        LOG(f"head weight loaded mem={torch.cuda.memory_allocated()/2**30:.2f}GiB free={torch.cuda.mem_get_info()[0]/2**20:.0f}MiB")
        rt_cand.reset(); wait_all()
        rt_cand._head_holder.clear()
        g_combo = gm.capture(
            "cand_40_head_argmax_fused_combo",
            lambda: rt_cand.launch_with_head(head_w, head_mod),
        )
        cap_vals, cap_idx = rt_cand._head_holder[-1]
        rt_cand.reset(); wait_all()
        g_combo.replay(); wait_all()
        eager_vals, eager_idx = head_mod.head_argmax(
            rt_cand.layers[-1].mws.out.clone().contiguous(), head_w
        )
        combo_exact = bool(torch.equal(cap_vals, eager_vals) and torch.equal(cap_idx, eager_idx))
        combo_finite = bool(torch.isfinite(cap_vals.float()).all().item())
        combo_us = gm.time_us("cand_40_head_argmax_fused_combo", min(CFG.time_reps, 10))
        RESULT["head_combo"] = {
            "flag": "Q4_HEAD_ARGMAX_FUSED",
            "graph_capture": True,
            "combo_exact": combo_exact,
            "finite": combo_finite,
            "vals_shape": list(cap_vals.shape),
            "idx_shape": list(cap_idx.shape),
            "hidden_shape": list(rt_cand.layers[-1].mws.out.shape),
            "combo_graph_us": combo_us,
            "head_stage_delta_vs_core_us": combo_us - cand_nofuse_us,
        }
        LOG("head_combo", json.dumps(RESULT["head_combo"]))
        gm.remove("cand_40_head_argmax_fused_combo")
        g_combo = None
        del head_w
        py_gc.collect(); torch.cuda.empty_cache(); wait_all()
    except Exception as exc:
        RESULT["head_combo"] = {"error": repr(exc), "traceback": traceback.format_exc()}
        LOG("head_combo ERROR", repr(exc))

# ---- 10. Host AR boundary guards (native fast-fail) ----
buf = torch.zeros(64, dtype=torch.bfloat16, device=DEV)
st = stream_ptr()
ptr = ctypes.c_void_p(buf.data_ptr())
T = L["target"]
guards = {}
def check(name, fn):
    try:
        guards[name] = int(fn())
    except Exception as exc:
        guards[name] = repr(exc)
check("n0", lambda: T.q4_target_host_ar_nt_launch(ptr, 0, ctypes.byref(hostar_comm.pc), 1024, st))
check("n_odd", lambda: T.q4_target_host_ar_nt_launch(ptr, 3, ctypes.byref(hostar_comm.pc), 1024, st))
check("n_too_big", lambda: T.q4_target_host_ar_nt_launch(ptr, 8194, ctypes.byref(hostar_comm.pc), 1024, st))
check("nt_0", lambda: T.q4_target_host_ar_nt_launch(ptr, 64, ctypes.byref(hostar_comm.pc), 0, st))
check("nt_not32", lambda: T.q4_target_host_ar_nt_launch(ptr, 64, ctypes.byref(hostar_comm.pc), 1000, st))
check("nt_too_big", lambda: T.q4_target_host_ar_nt_launch(ptr, 64, ctypes.byref(hostar_comm.pc), 1056, st))
bad = type(hostar_comm.pc)()
bad.hdata = hostar_comm.pc.hdata; bad.hflags = hostar_comm.pc.hflags
bad.rank = RANK; bad.gen = 0; bad.enabled = 0
check("disabled", lambda: T.q4_target_host_ar_nt_launch(ptr, 64, ctypes.byref(bad), 1024, st))
RESULT["guards"] = guards
LOG("guards", json.dumps(guards))

# ---- 11. frozen integration + dispatch manifest checks ----
RESULT["frozen_integrations"] = validate_frozen_integrations()
RESULT["dispatch_m3_rules"] = validate_dispatch_table()
RESULT["hostar_stats"] = hostar_comm.stats() if hostar_comm else None

# ---- 12. manifest + result write ----
manifest = build_manifest(repo_root=RUNTIME_ROOT.parents[1], build_dir=default_build_dir())
if RANK == 0:
    write_manifest(OUT_DIR / "mono_runtime_v1_manifest.json", manifest)
    RESULT["manifest_path"] = str(OUT_DIR / "mono_runtime_v1_manifest.json")
out_path = OUT_DIR / f"mono_runtime_v1_tp2_result_r{RANK}.json"
out_path.write_text(json.dumps(RESULT, indent=1, ensure_ascii=False) + "\n")
LOG("wrote", str(out_path))
wait_all()
dist.destroy_process_group()