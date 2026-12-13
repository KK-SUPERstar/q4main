# TP2 concurrency consistency and graph gaps (2026-12-13)

## Four-cell characterization

Service 8101, standard configuration, QSA/GDN sigmoid enabled, greedy, seed=123, ignore_eos, 32 decode tokens. Eight rounds per cell; serial references were checked twice for exact token equality.

| Cell | Composition | Requests | Divergent requests | First divergence |
|---|---|---:|---:|---|
| 1_serial | four prompts, one at a time | 32 | 0 | - |
| 2_batch | [prompt0,prompt1] and [prompt2,prompt3] | 32 | 11 | 12-15 |
| 3_batch | [prompt0,prompt1,prompt2] | 24 | 1 | 13 |
| 4_batch | [prompt0,prompt1,prompt2,prompt3] | 32 | 3 | 12, 15, 20 |

Raw JSON: /root/private_data/q4tmp/opt_20261213_1335/rccl_ab/classify_four_cells.log

Conclusions:

- The serial path is stable; weights, seed, and single-request decode are not the primary cause.
- Divergence is not limited to batch=3 padded to graph size=4. Batch=2 is worst, and batch=3/4 also diverge.
- The same graph size=4 does not have a fixed result. Request arrival order, rank launch timing, or collective completion order remains involved.
- MTP acceptance stays blocked and MTP remains disabled.

## Inter-graph gaps

Source: /root/private_data/q4tmp/opt_20261213_1335/hp_base/hp.db. Steady window starts at 1797143770e9 ns. Complete decode graphs were grouped by HIPOPS._Index; each graph has median 1948 kernels, 81 ncclDevKernel_Generic_4 kernels, and 443 linear_kernel kernels. The first warm-up outlier was excluded.

| Rank | In-graph span median | Inter-graph GPU gap median | p10-p90 | Graphs |
|---|---:|---:|---:|---:|
| TP0 | 38.055 ms | 17.821 ms | 17.396-18.680 ms | 254 |
| TP1 | 41.293 ms | 14.626 ms | 14.349-15.658 ms | 251 |

The 1948 kernels inside one graph are effectively continuous; the idle interval is between the final kernel of one graph and the first kernel of the next graph. TP1 is about 3.24 ms slower inside the graph, so the two rank cycles are not aligned. This is consistent with RCCL waiting and the fork behavior, but does not prove RCCL is the only root cause.

A post-warm-up startup gap of about 1.1 s exists and is not representative of steady state.

## Batch-invariant experiments

1. `VLLM_BATCH_INVARIANT=1` failed before startup because flag_gems had already registered a Python CUDA override for `aten::mean.dim`.
2. A temporary `Q4_BATCH_INVARIANT_AR=1` hook routed only floating-point TP all-reduces through fixed-rank all-gather plus a deterministic Triton sum. Graph capture and service startup succeeded, but concurrency parity was still only 16/27 exact (standard was 17/27 in the paired short run). Divergence positions remained 12-20. This rules out RCCL reduction order as the sole root cause.

The temporary communicator hook was removed and the installed file was byte-for-byte restored. The service is back on the standard environment and health=200.

## Next instrumentation

1. Add rank, graph index, first/last kernel timestamps, and collective sequence to one request window, then align the first divergent token across ranks.
2. Keep this read-only first. If rank launch skew is confirmed, inspect decode scheduler padding, RCCL stream/sequence, graph replay barriers, and state-buffer ownership.
3. Keep MTP disabled until exact concurrent parity is restored; defer Linear structural changes.
