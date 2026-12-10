# Decode MoE operators — M<64 slice (Decode GEMV + Grouped GEMM)

**Status: HIP kernels offline-compiled only; NOT run on a DCU in this phase.**
All numeric claims below are either CPU-reference correctness or static offline
codegen取证. No "measured performance" is asserted for the device kernels.

## 1. Division of labor (boundary)

| Range | Owner | Evidence |
|---|---|---|
| M ≥ 64 (decode/prefill matrix tiles) | Main agent, `gemm_dumma_candidates.hip` (DUMMA `v_mmac` c00–c15, minimum BM=64) | `q4_gemm_launch` refuses any shape `M % BM || N % BN` and returns `-1`; the caller keeps the FMA path — fallback contract, no silent degradation. |
| M < 64 decode (M=1 GEMV; M=2…64 grouped) | This slice, `ops/gfx906/src/moe/moe_gemv_decode.hip`, `moe_grouped_gemm_decode.hip` | This report. |

**Why no small-M matrix tile (adopted as settled fact, not re-argued).** At
M=1 decode, BoltOPs fused_moe on gfx936 lowers the 2048-wide contraction to
vector/scalar `v_fmac`; the IR-level `hcu.mmac` count is 0. Reported throughput
is only ~1.4 TFLOPS at M=1 and ~2.5 TFLOPS at M=4. The decode bottleneck is HBM
bandwidth and kernel-launch overhead, not compute, so shrinking the DUMMA tile
below BM=64 would not pay off. Production shapes (hard-coded): 256 routed
experts + 1 shared, top-8; `moe_intermediate_size=512`, shared inter=512;
gate+up K=2048×N=512, down K=512×N=2048; SiLU; TP2 split modeled per single
card (TP detail audited elsewhere).

Reference bandwidth anchors (background口径): gfx936 HBM copy ceiling
1.35 TB/s; `hc_combine_norm` measured 1.22 TB/s ≈ 90% (BoltOPs official,
BW151, 2026-09-20; the referenced `docs/ops/fused_moe/performance_report*`
files are not present in this checkout and were not re-derived here).

## 2. Kernel design choices

### 2.1 Decode GEMV (`moe_gemv_decode.hip`, M=1)
- **One sentence:** bandwidth-bound vectorized bf16 FMA, all top-8 routed experts
  plus the shared expert served from a single kernel launch; no matrix core.
- Per-expert slot = one CTA; `grid.x = TOPK + 1`. Each CTA fuses gate+up →
  SiLU(gate)·up (activation held in LDS) → down, then `atomicAdd` of the
  routing-weighted partial into the output. Host issues one launch.
- K-stream loaded 128-bit (`uint4` = 8 bf16 per load); fp32 register
  accumulation; warp-shuffle row reduction.
- Routing gather: `route_ids[TOPK]` selects the expert weight slice; the token
  row `x[K_UP]` is read directly.

### 2.2 Grouped GEMM (`moe_grouped_gemm_decode.hip`, M=2…64)
- **One sentence:** same bandwidth-first FMA design, one launch over the top-8
  slots, tokens of an expert processed one at a time with activation in LDS.
- Template on padded token capacity MAXM ∈ {8,16,32,64}; runtime M ≤ MAXM.
- **Routing gather (decode vs prefill difference, explicit):** prefill keeps
  tokens in `[M,K]` and gathers weights per expert; decode first gathers tokens
  into a grouped `X[E][MAXM][K]` buffer, plus `route_ids/route_w`. The kernel
  consumes that grouped layout directly; the index gather lives upstream.
- A `du_mma` 16×16×16 bf16 mmac variant for M near 64 was evaluated but left
  un-instantiated this round (cut item, §6). It is **not** issued for M<16.

## 3. CPU reference correctness

Program: `acceptance/checks_moe_decode/reference_moe_decode.cpp` (plain CPU,
g++ 8.5, no DCU). Replays both code paths with bf16 inputs and fp32
accumulation, against an independent bf16 naive per-expert GEMM; a separate
fp64 naive run records quantization fidelity only.

- Gate: same-precision algorithmic match, abs < 1e-3 and rel < 1e-3.
- Coverage: GEMV M=1; Grouped M ∈ {2,4,8,16,32,64}; 3 distinct top-8 route
  combinations per grouped M.
- **Result: 19/19 PASS, 0 FAIL.** Algorithmic error is exactly 0.000e+00
  (max abs and rel) on every case. fp64-vs-bf16 quantization relative error
  ranges 3.04e-3 … 3.72e-3 (informational; bf16 input rounding, not a kernel
  arithmetic defect). Machine-readable: `acceptance/checks_moe_decode/ref_result.json`.

| Variant | M | Route sets | PASS | FAIL | Alg max-abs / rel |
|---|---|---|---|---|---|
| gemv | 1 | 1 | 1 | 0 | 0 / 0 |
| grouped | 2,4,8,16,32,64 | 3 each | 18 | 0 | 0 / 0 |

## 4. Offline ISA取证

Pipeline (mirrors `acceptance/checks_isa/isa_levels.py`):
`clang++ -x hip --offload-arch=gfx936:sramecc+:xnack- --cuda-device-only -S
-emit-llvm` → `llc -march=amdgcn -mcpu=gfx936 -O3 -filetype=obj` →
`llvm-objdump -d` histogram + `llvm-readelf -n` resource metadata.
Recorder: `acceptance/checks_moe_decode/isa_audit.py`; JSON:
`acceptance/checks_moe_decode/isa_report.json`.

> Static instruction counts are a codegen snapshot ONLY. They are **not** a
> utilization, bandwidth, or performance metric; loop bodies are counted once
> and do not reflect dynamic issue rate.

| Kernel | v_mmac | v_mfma | v_fma | v_fmac | v_pk_fma | ds_read | ds_write | flat_load/store | VGPR | SGPR | LDS (B) | scratch (B) | spill |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| moe_gemv_decode | **0** | 0 | 3 | 2 | 4 | 4 | 2 | 0 / 0 | 78 | 75 | 6144 | 0 | false |
| moe_grouped_gemm_decode | **0** | 0 | 12 | 8 | 16 | 16 | 8 | 0 / 0 | 93 | 82 | 6144 | 0 | false |

(Grouped object contains 4 template instantiations d00–d03; resource maxima
shown above.)

**Required answers:**
- **GEMV `v_mmac` = 0?** Yes. Both `v_mmac` and `v_mfma` are zero in the
  GEMV object; the contraction lowers to `v_fma`/`v_fmac`/`v_pk_fma` only. This
  confirms the GEMV stays on the vectorized FMA, bandwidth path and does not
  dispatch a matrix core. (`gemv_mmac_is_zero: true` in `isa_report.json`.)
- **Grouped GEMM mmac by M?** The shipped FMA instantiations also report
  `v_mmac=0` at every padded M ∈ {8,16,32,64}. No MMA instantiation was built
  this round, so the M threshold at which an mmac variant would become
  worthwhile is **N/A pending real-device evaluation** (§6).
- **VGPR/scratch overflow?** None. VGPR 78 (GEMV) / 93 (grouped), scratch
  private segment 0, spill instructions 0, SGPR spill 0.

## 5. Real-device verification pending

- Achieved HBM bandwidth for both kernels vs the 1.35 TB/s ceiling and the
  1.22 TB/s `hc_combine_norm` anchor.
- Head-to-head vs BoltOPs fused_moe at M = 1, 2, 4, 8 (latency, TFLOPS, GB/s).
- Launch-overhead measurement: single fused launch vs the 8-host-loop-launch
  baseline; B12仿真 attribute cited 1218 launch/step ≈ 53.6% of step time.
- LDS residency of the 512-float intermediate activation; down-stage reuse.
- Shared-expert gate scaling and atomic-contention behavior under batch.

## 6. Cut / unfinished items and reasons

- **Optional grouped `du_mma` mmac variant (M≈64):** not instantiated. Time
  box; shipped grouped kernel is FMA-only. To be revisited on-device only after
  the FMA path bandwidth is measured.
- **No real-device run, no real bandwidth/launch numbers:** offline phase
  forbids DCU allocation; correctness is established on CPU only, ISA on static
  codegen only.
- **TP2 intermediate-dim split:** out of this slice; modeled per single card.
- **`docs/ops/fused_moe/performance_report*`**: referenced as background in the
  brief but absent from this checkout; BoltOPs small-M TFLOPS and 90% bandwidth
  figures were not independently re-measured here.

## 7. Reproducibility notes

- Toolchain: DTK 26.04, LLVM17 `clang++`/`llc` in `$Q4DTK/llvm/bin`,
  LLVM18 `llvm-objdump` in `$Q4DTK/aillvm/bin`. Target
  `--offload-arch=gfx936:sramecc+:xnack-`.
- Offline HIP two-stage route: `-S -emit-llvm` then `llc` (direct `-c` omits
  OCML and fails), per the established仓 convention.
- Commit hygiene: kernels and acceptance artifacts are added with
  `git commit --only -- <paths>`; no `third_party/`, `vendor_patches/`,
  `acceptance/perfsim/`, `acceptance/checks_isa/`, or main-agent GEMM files
  touched.
