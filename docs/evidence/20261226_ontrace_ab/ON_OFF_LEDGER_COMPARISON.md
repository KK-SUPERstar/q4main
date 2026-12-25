# 同版本 Mono ON/OFF step ledger A/B（2026-12-26 02:40–02:48）

口径：FULL_DECODE_ONLY、M=3 speculative verify、每 rank 最后 80 个稳态 step；CUDA event 插桩运行，不作为无探针正式成绩。

| stage | ON ms | OFF ms | OFF−ON ms |
|---|---:|---:|---:|
| step_gpu_ms | 16.7323 | 18.5250 | +1.7926 |
| target_gpu_ms | 13.7794 | 15.5507 | +1.7713 |
| sample_gpu_ms | 2.8817 | 2.9046 | +0.0229 |
| exec_gpu_ms | 13.8443 | 15.6157 | +1.7714 |
| handoff_gpu_ms | 0.0062 | 0.0062 | -0.0001 |
| between_steps_gpu_ms | 0.0070 | 0.0069 | -0.0002 |
| propose_gpu_ms | 2.2774 | 2.3022 | +0.0249 |
| draft0_gpu_ms | 1.1613 | 1.1767 | +0.0154 |
| draft_next_gpu_ms | 1.0770 | 1.0877 | +0.0107 |
| verify_gpu_ms | 0.5387 | 0.5375 | -0.0012 |
| head_gpu_ms | 0.4891 | 0.4874 | -0.0018 |
| commit_gpu_ms | 0.0214 | 0.0213 | -0.0002 |

带 ledger 端到端：ON 126.750 TPS / 7.890 ms TPOT，reference/repeat=True/True；OFF 114.503 TPS / 8.733 ms，reference/repeat=True/True。


结论：Mono hybrid(moe) 的可测收益集中在 target/exec 段（TP0 target 中位减少 1.771 ms），sample/MTP 段基本不变；因此下一结构池仍是 40 层 target 内 GDN/QSA→HC→MoE 全链，MTP epilogue 是独立第二池。
