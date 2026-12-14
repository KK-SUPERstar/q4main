# HC / MoE / GDN HIP candidate repair (CPU phase)

2026-12-14, `main@c2795d7` before edits. `/dev/kfd` absent; no GPU inference or throughput data from this round. The validated BF16 TP2 + FP32 GDN state + single-user MTP production path remains the acceptance baseline. New candidates are **not enabled or installed as release libraries**.

## Source contracts and repair

| Candidate | Existing mathematical asset | Corrected gap | Remaining production gate |
| --- | --- | --- | --- |
| HC down/up/mix | `acceptance/math/test_hc_gemv.py`, HC shape guard and BF16 RNE helper | Real HC is 4×2048 and up weight `[8192,256]`; old kernel assumed 4×512 and skipped BF16 down/gate rounding. New up kernel tiles 128 outputs/CTA and rounds Linear outputs before SiLU/sigmoid. ABI version 2 rejects the old `.so`. | Graph-safe transposed-weight prewarm, actual GPU output and token parity, full-chain throughput A/B. Prior prototype was 12.8% slower and diverged. Opt-in `Q4_HC_HIP_CANDIDATE=1` still requires ABI-2 library. |
| MoE grouped indirect | `acceptance/math/test_moe_bf16_indirect_cpu.py`, expert bounds proof | Old CPU test and HIP down used `silu(h)·h`; real SwiGLU uses distinct gate/up halves and a BF16 intermediate. New kernel broadcasts `[M,K]` input to experts and safely zeros invalid-ID output. Wrapper enforces `N1=2*K2`, `N2=K`, Top-8 and keeps route weights FP32. ABI version 2 rejects the old `.so`. CPU test now includes gate=1/up=2 counterexample. | Current model uses monolithic routing; no candidate routing/shared-expert wiring. Need route, shared expert, padding, output rounding and target-logit comparisons before any production dispatch. |
| GDN conv+scan | `acceptance/math/verify_gdn_history_gfx936.py`, repaired Q/K full-history writes | New `q4_gdn_conv_scan_indexed_bf` accepts persistent int32 device slot index and per-slot strides; both scan and Q/K commit use the same slot read on device. Existing ABI preserved. Python wrapper no longer reads GPU scalar in indexed branch. | Current production uses native conv+recurrent for arithmetic consistency; candidate is not called. Need indexed graph replay across changing slots, FP32 state and MTP rollback equivalence, then full-chain A/B. |

Open-source contract checks: vLLM's MoE API exposes routing, gate/up/down and shared experts separately (https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/fused_moe/). Modular MAX GDN passes mutable device slot IDs into convolution and recurrence (https://github.com/modular/modular/blob/main/max/python/max/pipelines/architectures/qwen3_5/layers/gated_deltanet.py). Halo's Qwen4 HC discussion explicitly distinguishes fused FP32 math from upstream BF16 intermediate rounding (https://github.com/whitecircle/halo/blob/main/agent-docs/optimization/hyper-connection-kernels.md). These are design cross-checks, not performance evidence for gfx936.

## Offline verification

- `hipcc --offload-arch=gfx936 -O3 -std=c++17 -x hip -fsyntax-only` passed for all three candidate source files.
- `hipcc --offload-arch=gfx936 -O3 -std=c++17 -fPIC -shared` produced three isolated candidate libraries in `/root/private_data/q4tmp/hip_candidates_20261214/`; no release or installed library was replaced. `nm -D` showed the existing exports plus `q4_gdn_conv_scan_indexed_bf`.
- `tools/build_hip_candidates.sh` passed shell preflight and rebuilt all three opt-in library names into `/root/private_data/q4tmp/hip_candidates_20261214/repro/`, without replacing production libraries. HC/MoE loaders require candidate ABI version 2, so old libraries cannot be used accidentally with the new Python shapes.
- Python `py_compile` passed for modified overlays and CPU reference.
- Repository `tools/preflight.py py` passed for the CPU reference. Its standalone import smoke could not import the overlay modules outside their package, and the bare Python environment could not load the GPU backend (`librocm_smi64.so.2`); all modified overlays passed `py_compile` and installed/source byte checks instead. Ruff is unavailable on this no-card notebook.
- HC real `[1,256]×[256,8192]` CPU reference produces `[1,2048]`; 352/2048 BF16 output elements differed when the old FP32-gate shortcut was substituted, confirming the intermediate rounding is load-bearing.
- Corrected MoE CPU reference passed broadcast input, distinct gate/up, expert permutation and boundary cases. Gate=1/up=2 gave 11.6875 versus old formula 5.8485 in the eight-term example.

The CPU tests validate model equations and source contracts, not compiled GPU arithmetic or end-to-end equivalence. No candidate speedup is claimed.

## Hardware component verification (2026-12-14)

Both gfx936 cards became available after the CPU phase. The three rebuilt candidate libraries in `/root/private_data/q4tmp/hip_candidates_20261214/repro/` were tested in isolation; no release library was replaced. `tools/verify_hip_candidates_gpu.py` contains the synthetic component and graph replay checks.

| Candidate | GPU result | Acceptance scope |
| --- | --- | --- |
| HC | At real `HC=4`, hidden 2048, rank 256: `M=1` down and up/mix matched BF16 exactly; `M=2` down differed in 1/544 elements by `2.38e-7`, up/mix matched exactly. Captured graph replay matched candidate eager output. | Component only; full-model token identity and throughput remain open. |
| MoE | 8 distinct routed expert IDs; W13 `[16,1024,2048]`, W2 `[16,2048,512]`. Up differed in 1 BF16 element (max `4.88e-4`), down in 7 (max `9.77e-4`); captured graph replay was stable. | Component arithmetic is close, not bitwise equal; routing/shared expert and full-model acceptance remain open. |
| GDN | Existing `verify_gdn_history_gfx936.py` passed BF16/FP32/FP32 combinations and full Q/K and V history writes. New indexed ABI captured once and replayed slots `1→0→1`, with exact history and state error at most `1.19e-7`; invalid slot `-1` changed no output or state. | Device slot semantics verified synthetically; production model still calls native conv/recurrent. |

## HC full-model gate (rejected)

The HC opt-in service loaded the isolated ABI-2 library in both TP workers, captured the model graphs, and returned health 200. `tools/measure_hc_candidate.py` compared six prompts and two repeated 256-token prompts with the saved same-launcher MTP1 baseline (`seed=123`, greedy, `ignore_eos`). Output: `/root/private_data/q4tmp/hip_candidates_20261214/live_hc/measurements.json`.

| Metric | Saved MTP1 baseline | HC candidate |
| --- | ---: | ---: |
| Median of six prompt rates | 48.098 tok/s | 10.604 tok/s |
| Four 256-token rates | 49.429 / 48.007 / 49.119 / 48.092 tok/s | 10.653 / 10.639 / 10.628 / 10.623 tok/s |
| First token mismatch across eight cases | — | positions 2, 91, 4, 2, 91, 2, 91, 2 |
| Two repeated outputs | exact | exact |

The same-day standard-path rerun on the same machine and port returned 46.863 tok/s median, 8/8 token arrays identical to the saved reference, and exact repeated outputs. It did not map the candidate library in TP0. Its result is `/root/private_data/q4tmp/hip_candidates_20261214/live_baseline/measurements.json`; health was 200 after the run. Against this rerun, the candidate is 77.4% slower (10.604 versus 46.863 tok/s) and 8/8 prompts diverge. This candidate fails both token identity and speed gates and remains disabled by default.

The HIP launch geometry identifies a concrete bottleneck: `hc_gemv_kernel` assigns 256 columns per CTA, so the real `M=1,N=272,K=8192` down projection launches only two CTAs and serially traverses K in each. The up/mix kernel launches 16 CTAs for `M=1,HC_DIM=2048`. `tools/bench_hc_candidate_gpu.py` captured 20 identical calls in a graph, replayed it 30 times on gfx936 while the standard service was idle, and measured **1071.759 μs/down call** versus **41.430 μs/up-mix call** with GPU events. This isolates the down kernel as the dominant candidate cost, although it is a synthetic-weight component measurement rather than an in-service profiler trace. A K-split/tiled redesign must first beat the existing projection in a graph microbenchmark and then pass the same full-model token gate. The component checks do not establish full-model equivalence, as this run demonstrates.
