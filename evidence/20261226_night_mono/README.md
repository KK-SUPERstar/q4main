# Night Mono fusion audit (2026-12-26)

Target >200 tok/s was not reached. Theoretical estimates and truncated diagnostic output are not reported as measured speedups.

## Baseline

Host P0 + GDN Strided + same-source rebuilt Mono L15 MoE hybrid, TP2/BF16/MTP K=2/single request/FULL_DECODE_ONLY, n=256:

- r1: 127.434 TPS, 7.847 ms TPOT, reference_exact=true, repeat_exact=true.
- r2: 127.433 TPS, 7.847 ms TPOT, reference_exact=true, repeat_exact=true.
- tokens/event: 2.429 / 2.125 / 2.008 / 2.429.

The n=128 diagnostic reference mismatch begins at token 129 because the reference has 256 tokens while the candidate has 128; repeat_exact=true. It is a length/truncation mismatch, not a first-128 divergence.

## Trace

One profiled M=3 step summed GPU events to 17.458 ms TP0 and 23.878 ms TP1. Event sums include concurrent streams and NCCL wait/spin and are not critical-path wall time.

TP0: hc_moe 5.968 ms/42; split-K GEMV 4.493 ms/223; RCCL 2.000 ms/90; QSA 1.051 ms/76; elementwise/copy 0.927 ms/186; head/argmax 0.716 ms/5; HC small kernels 0.658 ms/132; GDN strided 0.461 ms/30; D2D 0.445 ms/93. TP1 RCCL was 8.436 ms/90, indicating skew/wait requiring aligned ON/OFF attribution.

## Wiring boundary

Production active segment is `Q4_MONO_SEGMENTS=moe`: MLP HC combine/mix + routed MoE + shared expert, then Python dist.all_reduce. Isolated GDN/full-layer chain kernels are not production-proven for token equivalence, MTP rollback, changing slots, graph replay, or cross-request isolation. Q4_GDN_FUSED is M=1 non-spec only and does not cover steady M=3 verify.

## Next order

1. Same-version Mono ON/OFF trace and TP0/TP1 NCCL skew attribution.
2. GDN/QSA-to-HC boundary copy/workspace elimination with MTP rollback, slot/graph and isolation gates.
3. HC/MoE phase overlap without changing BF16 accumulation order.
4. MTP draft GEMV+argmax epilogue fusion.
5. Bounded RCCL overlap only after wait attribution.

## Hashes

- r1: 6550e79661b58f124688f2901b113a1684362bd5fa141b83ed276f427a8b5bfd
- r2: 704ec2f445c99639753f8a14d786907d6a645982d2fc92ac80a9872fbe342743
- n128 diagnostic: dbd9b87d17c053cdfe5e4d73cf14b042a053421758084ba51f64fc2b86ae2c22
- attribution: 9351d1678a66e3b083a9e3ac1b2e91a211fb10acdf6e247ff1487aa3831db3f4
- Mono .so: bc6c5f27dd56b788fac139693896621dd57e8b202df45e92b374d75aa1c8f660
- model patch: 1b8ef8e12b0af670a3be7480b9e27647b3c01c6a5717c6feac7b330addbad1bc

Local q4main evidence commit: 722180202a3ebdc3ba339f3b54961b0f1e2c56b9. Raw JSON/logs/source snapshots remain on the instance.