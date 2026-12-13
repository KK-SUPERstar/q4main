# GDN consistency repair and single-user MTP activation

Date: 2026-12-13 (Asia/Shanghai). BF16 TP2, gfx936, localhost:8101.

One-token MTP is enabled and verified in single-user admission mode. Other API requests queue. True mixed prefill/decode concurrency still has a reproducible divergence and is not accepted as fixed.

## Accepted execution path

- Source repair commit: 6e10500.
- Standalone GDN decode now uses the same recurrent arithmetic as mixed/speculative verification. Device slot indexing and FP32 recurrent state are preserved.
- Q4_GEMV_SPLITK_PREFILL=1 extends split-K Linear dispatch across the former 16-row boundary in at most 16-row chunks, reusing the resident scratch on the current stream.
- VLLM_GDN_DECODE_KERNEL=triton prevents MTP from automatically selecting the separate CUDA fused GDN branch. Q4_GDN_SIGMOID_NORM remains enabled.
- MTP uses method=mtp, num_speculative_tokens=1, max_num_seqs=1, FULL_DECODE_ONLY graphs with capture sizes [1,2].
- BF16 weights/activations, FP32 recurrent state, max_model_len=8192 and gpu_memory_utilization=0.92 are retained.

The canonical launcher is tools/serve_tp2_decode.sh. It enables split-K and the prefill extension by default, pins Triton GDN, queues other requests, and enables one-token MTP. Q4_MTP_TOKENS=0 disables MTP on the next restart while retaining single-user admission. Changing the control file does not recapture an existing process.

## Hardware validation

| Check | Result |
| --- | --- |
| GDN standalone vs mixed entry | 3 seeds x 64 steps: exact BF16 output, FP32 state and convolution history |
| Recurrent same row at batch 1/4 | 3 seeds x 64 steps: exact output and FP32 state |
| Two-token verification vs sequential execution | Exact for all three seeds |
| Accepted-token counts 1 and 2 | Exact continuation output/state after rollback for all three seeds |
| Device-slot changes during graph replay | Four replays per seed: exact complete state/history and output |
| Linear row counts | 1/2/4/16/17/19/24/32/64/129 exact against rowwise dispatch at three real weight shapes |
| Linear 19-row graph replay | Three replays per weight shape: exact |
| Serial MTP vs repaired non-MTP | 8/8 cases, 1,536 final output tokens, exact token IDs |
| API callers at concurrency 2/3/4, queued | 27/27 exact; serial post-checks exact |
| 128-token outputs, long prompt and delayed arrivals, queued | 14/14 exact against saved non-MTP references |
| Endpoint health after validation | 200 |

Serial prompts cover arithmetic, primes, Chinese geography and AI history, at 128 or 256 generated tokens. The long request contains 104 repetitions of a ten-token sentence plus its prefix, and generates 128 tokens. Delayed-arrival tests submit a request after one second. These queued API tests are not simultaneous GPU decode throughput tests.

tools/verify_gdn_recurrent_consistency.py and tools/verify_splitk_prefill_consistency.py retain the hardware regressions. Python syntax/import preflight passed for both tests and the Linear overlay. Shell preflight and git diff --check passed. The source overlays and installed files were verified byte-for-byte.

## Measured output speed

Only emitted final target tokens count toward throughput. Drafted tokens are not added.

| Mode | Admission limit | Median output tok/s | 256-token repeats, tok/s |
| --- | --- | ---: | --- |
| Repaired non-MTP reference | 64 | 35.206 | 35.882 / 35.889 / 36.004 / 35.229 |
| Accepted Triton GDN + MTP | 1 | 48.098 | 49.429 / 48.007 / 49.119 / 48.092 |

The median uses six prompt/length cases. Repeats are separate identity checks. The admission limits differ, so this is not an isolated estimate of the MTP-only speedup.

The accepted process recorded 2,350 drafted tokens and 1,906 accepted draft tokens: acceptance 81.106%. These counters prove the speculative path was active; the output speed above is calculated independently from streamed final token IDs.

## Rejected and remaining cases

1. Shared recurrent arithmetic alone passed 23/27 short concurrent results.
2. Adding the Linear prefill extension passed 27/27 short true-concurrency results. Four initial prompt lengths were 4/6/3/6, crossing 16 rows at a total of 19. A standalone comparison found 7/4/9 BF16 differences between the former framework GEMM and rowwise GEMV at the three test shapes.
3. Extended true-concurrency tests still passed only 13/14. An AI-history request diverged at token 22 when a long prefill arrived after one second. Source-level first-divergence attribution for this remaining case is pending. Admission is therefore restricted to one request.
4. The first MTP launch used the automatic CUDA fused GDN path. It was repeatable and measured 49.932 tok/s, but failed all eight non-MTP comparisons, including a prime-prompt first-token change from 25 to 220. It was rejected. Selecting Triton restored all eight comparisons. Standalone random-input normal-vs-fused norm checks at rows 1/2/6/19/1044 were exact, so those tests do not establish that the isolated Norm operator is the root cause of the complete CUDA branch mismatch.

Native MoE remains the production expert path. This work does not claim that general mixed-batch consistency or the 100 tok/s target is complete.

## Evidence and current process

Raw evidence: /root/private_data/q4tmp/opt_20261213_1335/gdn_fix_mtp/.

- final_receipt.json: process command/environment, source/library hashes, health and final counters.
- shared_recurrent_extended.json, linear_fullrows_results.json: component regressions.
- shared_fullrows_concurrency.log, shared_long_gate.json: true-concurrency results before admission restriction.
- shared_measurements.json: repaired non-MTP reference token IDs.
- mtp1_measurements.json, mtp1_measurement_summary.json: accepted serial comparisons and speed.
- mtp1_gate.json, mtp1_long_gate.json: accepted queued request checks.
- mtp1_metrics.txt, mtp1_serve.log: speculative counters and startup.
- mtp_cuda_attempt/: rejected CUDA-path launch and measurements.

Validated APIServer PID: 224829. Precision, context size and memory utilization are unchanged in its recorded command. No further restart was required to persist the equivalent validated flags in the launcher.
