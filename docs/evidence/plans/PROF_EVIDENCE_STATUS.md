# PROF evidence status (2026-12-09)

## What was measured

`docs/l5/TP2_LIVE_REPORT.md` reports **1.96 tok/s decode / 1.79 tok/s e2e** on
2x gfx936 TP2. Those numbers were taken with `QWEN4_PROF=1`, and that flag used
to swap `Qwen4ExpSparseMoeBlock.forward` for a diagnostic version which

* recomputed the shared expert from `replicate_shared_expert`,
* called `self.experts(hidden_states=hs, router_logits=hs)` directly,
* bypassed the production MoE path (including the fused/Triton branches).

So the timings described **a different forward pass than the one being served**,
and the tok/s figures cannot be quoted as the model's performance.

## What is valid

* The service really ran on two cards; the 7/7 functional checks in that report
  are about liveness, and they still hold.
* The wall-clock observation that first-token latency is dominated by on-site
  Triton JIT is consistent with `jit_monitor` warnings in the same logs. It is a
  qualitative reading, not a benchmark.
* The raw artefacts (logs, `prof_sections_r*.txt`) are kept unchanged.

## What was removed

The forward override and every installer that re-applies it:

| file | status |
|---|---|
| `patches/prof_moe_block.py.RETIRED` | retired, evidence only |
| `patches/prof_moe_split.py.RETIRED` | retired, evidence only |
| `patches/prof_moe_v2.py.RETIRED` | retired, evidence only |
| install-state `model.py` | override deleted, verified 0 `QWEN4_PROF` hits |
| `vendor_patches/.../model.py` | resynced to the install state (md5 equal) |

`patches/prof_sections.py` stays: it only adds `torch.cuda.Event` timers behind
`QWEN4_PROF=1` and never changes control flow.

## Rule from now on

A probe may add timers, counters and traces. It may not change which kernels run,
which modules are called, or the dtype/shape of any intermediate. Any future
tok/s number must come from a run with every gate at its default (all `0`), and
must state the gate vector next to it.
