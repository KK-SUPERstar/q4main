# Qwen4 split-K GEMV wiring (2026-12-13)

## Code path

`model.py` already calls `enable_qwen4_exp_low_latency_gemm` at model construction, but the installed AMD helper was a no-op and the repository overlay did not contain the module. Added a tracked `low_latency_gemm.py` implementation that wraps the exact unquantized vLLM linear methods, retains the original GEMM backend for fallback, allocates per-layer split-K scratch in `process_weights_after_loading` before graph capture, and dispatches BF16 contiguous inputs for M=1..16 with no bias. The hook is opt-in through `Q4_GEMV_SPLITK=1` and remains inactive under batch-invariant mode.

Compiled `libq4gemv_nt_splitk.so` for gfx936 and installed it beside the AMD model package. The live startup reported 473 wrapped linear methods on each worker. Model memory was 53.02 GiB per rank; full decode graph capture completed successfully at 0.39 GiB.

## Verification

- Updated `bench_gemv_sk` so any M=1 vs M=4 bit mismatch exits nonzero. Recompiled and ran the gate on six shapes (2048x2048, 4096x2048, 512x2048, 256x2048, 2048x512, 124160x2048): all six reported `ok`, exit code 0.
- Live 2304-token prompt + 128-token decode: 34.09 tok/s, TPOT 29.336 ms, SHA256 `92e6b4db03786a5ccb93bf00244d08cd95c80f7229acf45ecd5b03578d16bb7b`.
- Same workload before split-K at max-num-seqs=1: 20.62 tok/s, TPOT 48.496 ms, same SHA. This is a comparison across configs, not a strict paired benchmark; the standard 64-sequence production path previously measured about 19.5 tok/s.
- Concurrent parity sweep with split-K: 22/27 requests matched serial references, up from the previously measured 17/27 standard result; 5 still diverged, at tokens 3 and 5 in this short sample. MTP remains blocked until exact concurrent parity is achieved.

## Current state

8101 is running with `Q4_GEMV_SPLITK=1` and health=200. The helper source and updated M-invariance gate are in the main worktree. The compiled shared library is present in the gfx936 release directory and installed venv. The service's current output may differ from the historical baseline due to changed reduction order; validate application-level prompts before using this path for strict reproducibility.
