
## HC bitwise alignment + pure Hybrid token parity (2026-12-24 late)
- Located first systematic HC deviation in S2 up_gate_mix: production q4_hc_up_gate_mix_strided uses two fp32 accumulators (a0/a1 alternating), shfl_down width32 reduction + lane0 broadcast, fp32 sigmoid (no bf16 gate round), sum*0.25. Aligned mono S2 accordingly.
- Found production S0 `_hc_combine_norm_kernel` matches torch separate-mul/add (not fused FMA). Added `#pragma clang fp contract(off)` in hc_seg.inc; S0 combine ro now bitwise exact 0/32768 on 10/10 random trials.
- Matched S0 RMSNorm reduction tree to Triton [4 tiles x 512] layout: one warp per 512 tile, 64 lanes x 8 contiguous elements, warp xor tree, sequential sum of 4 tile partials, norm y=y*rrms; y+=y*w with contract off. xn now bitwise exact 0/32768 on 10/10 trials vs production Triton.
- Full production reference check (production _hc_combine_norm -> F.linear down -> hc_silu -> q4_hc_up_gate_mix_strided): ro/xn/lora/inj/bi all bitwise exact in 9/10 trials; one trial has 1/1024 lora element differing 1 bf16 ulp due hipBLAS down GEMM accumulation order (MFMA/BLAS tree).
- Fixed non-contiguous activation copy in q4_mono_hybrid._run (stride-272 injection views) and added Q4_MONO_SEGMENTS independent switch parsing (hc/gdn/qsa/moe/mtp; model.py guards HC hook on seg_enabled("hc")).
- Rebuilt /workspace/build/libq4layersplit.so with S0 contract/reduction + S2 fixes. Pure Hybrid eager service (Q4_MONO_MODE=hybrid, Q4_CUDAGRAPH_MODE=NONE) response for "Hello! Reply with one short greeting." max_tokens=24 temp=0 EXACTLY matches production reference response: "The user wants a short greeting. Simple.Hello! How can I help you today?" (completion_tokens=20 identical). Prior greedy drift eliminated.
- Full-graph Hybrid (Q4_MONO_MODE=hybrid, default FULL_DECODE_ONLY) also reproduces reference tokens exactly (completion 20, same content). 128-token greedy request 1.61s (~79.6 tok/s HTTP wall incl prefill) on Hybrid HC.
- Restored default Modular service after validation; HC hook remains opt-in via Q4_MONO_MODE=hybrid + Q4_MONO_SEGMENTS=hc.

## HC Gate4 negative result and fallback (2026-12-24 late night)
- S0 uint4 vectorized + norm preload; S2 shared-silu + weight prefetch; standalone: M1 S0 6.50us vs prod 4.60us, S2 7.18us vs prod 6.56us; M3 S0 6.28us vs prod 4.52us, S2 12.50us vs prod 12.29us (MT-shared S2 14.76us M3).
- Full-graph Hybrid HC with new S0 + MT S2: tps_median 102.521, tpot 9.754ms vs Modular 106.758 tps / 9.367ms. Gate1 still 0 mismatches for 48 cases; Gate4 failed (no stable gain).
- Per gate policy restored Q4_MONO_MODE=modular stable service; Hybrid opt-in via Q4_MONO_MODE=hybrid Q4_MONO_SEGMENTS=hc. Next: GDN gate template/recurrent-state alignment.
