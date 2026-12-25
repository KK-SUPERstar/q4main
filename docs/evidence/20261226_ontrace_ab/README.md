# 20261226 同版本 Mono ON/OFF ledger A/B

结论：本轮没有达到 200 TPS。Mono hybrid(moe) 收益可重复且集中在 target/exec GPU 段；sample/MTP 段基本不随 MoE 开关变化。结束时已恢复 ON 最佳环境并通过 n=256 exact/repeat 与跨请求/abort 复验。

## 数据

- 带 CUDA event ledger 的 A/B（不作为无探针正式成绩）：
  - ON：126.750 TPS / 7.890 ms，reference/repeat=True/True。
  - OFF：114.503 TPS / 8.733 ms，reference/repeat=True/True。
- 恢复 ON 后无 RECORD marker 的 n=256：127.683 TPS / 7.832 ms，reference/repeat=True/True。
- 稳态口径：最后 80 个 FULL_DECODE_ONLY、M=3 step，TP0/TP1 对称；TP0 step 16.7323 ms（ON）vs 18.5250 ms（OFF），减少 1.7926 ms；target 减少 1.7713 ms；sample 仅变化 +0.0229 ms。
- ON host 中位：exec 7.117 ms、sample 6.189 ms；host 与 GPU 异步重叠，不能与 GPU event 直接相加。
- 跨请求：A→长B→A→短C→A→客户端中断→A/异长B/A，token/text/logprob 全一致，最大 logprob 差 0；abort HTTP 200 后服务健康。

## 下一步结构池

1. target 仍约 13.78 ms：GDN/QSA→HC、HC→MoE 输入/norm、MoE→HC/residual 的中间张量与小 kernel 是主结构池。
2. sample 约 2.88 ms，其中 propose 约 2.28 ms、draft0/draft_next 约 1.16/1.08 ms（嵌套 event，不可相加）；MTP draft 整层与 head/argmax epilogue 是独立第二池。
3. `q4mono` 的 GDN/full-chain 与 peer AR 原型仍不能直接作为生产融合：真实 slot、MTP rollback、变化 graph、跨请求、通信对象和 Graph replay 未闭环；不得用隔离链耗时替代端到端 A/B。

## 文件

- `ON_OFF_LEDGER_COMPARISON.json/.md`：逐 rank 中位/p90 与差值。
- `trace_on_ledger_256.json`、`trace_off_ledger_256.json`：带 ledger 的 benchmark JSON。
- `on_ledger/`、`off_ledger/`：worker step JSONL 与状态。
- `restore_on_256.json`：恢复后正式 benchmark。
- `cross_request_restore_20261226.json`：跨请求与 abort 黑盒证据。
- `restore_on_env.sha256`、`restore_on_flags.txt`、`restore_on_restart.log`：恢复环境与启动记录。
