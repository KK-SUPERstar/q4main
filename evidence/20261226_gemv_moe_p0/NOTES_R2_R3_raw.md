# Round 2-3 MoE/GEMV working notes (2026-12-26)

## Microbench facts (window 3, window 4, window 5-r3)
- HBM pure stream read ceiling measured ~1.20 TB/s (mclk 1800, sclk 1500 MHz).
- GEMV trace 209 calls in Target: 7 main shapes cover 200 calls. Baseline mode0 200-call weighted sum ~3.307 ms.
- GEMV mode4 (rs=1 K>=1024 -> CW2/UB4; K<1024 -> CW1/UB4; rs>1 -> cg_opt UB4 batch + prefetched pv[RS] sum in zz=0..rs-1 order):
  - 3.307 -> 2.586 ms (-0.721 ms microbench); bitwise exact M=1..4 across 4 seeds and 40 weights and edge shapes.
  - mode5 (CW2/UB8) regressed badly (register pressure): 4.76 ms total.
  - mode6..13 (LDS-staged A shared by 8 warps + persistent grid-stride CTAs / non-persistent LDS): ALL bitwise exact including edge shapes and graph replay outputs, but slower than mode4 (LDS barrier overhead dominates small latency-bound GEMV). Kept in libgemv_opt_r3.so.
- MoE `hc_moe_kernel` Graph baseline per layer: M=1: 96.0 us, M=2: 118.9 us, M=3: 148.6 us (proj 39 layers at M=3 ~5.80 ms on synthetic weights; trace real ~5.54 ms).
- MoE ablations (all bitwise exact unless noted):
  - c1_dot (dot z independent reduce): ~0 us gain. c3_bar (barrier volatile spin): ~0 gain; s_sleep(64) 4.01 us vs 1.50 us barrier.
  - c2_hc (HC S1 unroll + S2 w4s prefetch): -1.48 us/layer (~0.058 ms/39 layers).
  - ns_s1 / ns_pb / ns_both / ns_both_hc (zero-shfl direct uint64 fragment loads): bitwise exact but SLOWER:
    - ns_s1 M1/2/3: 102.6/144.2/182.0 us; ns_pb: 102.3/131.8/165.7; ns_both: 108.8/157.2/199.1 (+50 us/layer at M=3!).
    - Root cause: original shfl redistributed COALESCED uint4 loads; direct lane fragment uint64 loads at drow*HIDDEN stride hit 16 scattered rows per wave -> destroyed coalescing. Never trade coalescing for fewer shfls on this part.
  - Next principled MoE idea (not yet tested): keep coalesced uint4 global loads -> LDS -> fragment-layout ds_read_b64 to eliminate shfl issue bottleneck without losing coalescing; plus address wave64 idle slots in S1 (only wave64 0..2 active for 768 tasks over 240 CTAs x 8 waves).
- MoE `__device__ unsigned long long q4_prof_ts[64]` in mono_runtime.cuh: even with `libmoe_prof.so` + `q4_prof_copy` kernel and ctypes argtypes fixed, raw values read back `[4294967299,1,1,1,1,0,1,1,-1]` (corrupted by cross-.so symbol/memory aliasing of non-static `__device__` global across many loaded MoE .so's). Do not use non-static `__device__` globals for profiling across many loaded candidate .so's; if needed later, pass explicit user-provided device buffer pointer into params/kernel.

## Window 5 full-model GEMV mode4 validation (started 2026-12-26 18:46:03)
- Candidate env = exact prod_env.raw + Q4_GEMV_SPLITK_SO=$E4/build/libgemv_opt_r3.so, Q4_GEMV_OPT_MODE=4, Q4_GEMV_SPLITK_FUSED=1, Q4_GEMV_SPLITK_CG=1.
- Production baseline .so untouched; EXIT trap stops candidate, starts baseline via start_prod_from_snapshot.py, waits health=200 (up to 27.5 min x 2 attempts), then runs post-restore A2 256-token baseline check.
- Results will be in $E4/results/w5_summary.json, full_w5/cand_B1.json, cand_B2.json, gate_sweep.json, xreq/, post_w5_base_A2.json, w5_restore_status.json.
