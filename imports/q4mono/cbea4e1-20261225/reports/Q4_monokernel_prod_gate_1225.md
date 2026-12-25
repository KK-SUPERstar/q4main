# Q4 MonoKernel 生产接入门禁报告（2026-12-25）

## 结论
已在独立 overlay `exp_mono_prod`（8118）跑通 40 层生产链路：profile/prefill M>4 回退 Modular，decode M≤4 走 Mono 第二核（HC MLP + MoE/Shared）。真实端到端性能已出数：TPS 中位 **117.476**（base1220 100.909，+16.4%），但 **参考输出一致性 FAIL**，依据门禁纪律立即回退；base1220（8117）已恢复 **health 200**。

## 门禁矩阵（PASS / FAIL / NOT TESTED）
| 门禁 | 结果 | 证据 |
|---|---|---|
| 256-token repeat_exact | PASS | `bench_exp_moe_m3.json` repeat_exact=true |
| 256-token reference_exact | FAIL | first_difference_1based=[45,10,3,45] |
| 6 用例 token 一致性 | FAIL | 2/6 一致；4/6 分叉，max logprob diff 1.64 |
| 跨请求状态隔离 | NOT TESTED | 被数值门禁阻塞 |
| 纯 Decode trace（Launch/RCCL/DRAM） | NOT TESTED | 尚未采集 |
| 单层真实权重绑定/alias | PASS（数值 FAIL） | 10 条 alias，router 一致；vs torch bf16 exact_frac 0.669、max_abs 2.441e-4 |

## 生产 A/B（256-token，MTP K=2，FULL decode graph，8192 ctx）
| 版本 | TPS 中位 | TPOT 中位 | 四行 TPS | tokens/event | 正确性 |
|---|---:|---:|---|---|---|
| base1220（8117） | 100.909 | 9.910 ms | 115.217 / 100.909 / 95.637 / 115.518 | 2.429 / 2.125 / 2.008 / 2.429 | 参考 |
| Mono 第二核（8118） | 117.476 | 8.512 ms | 134.841 / 117.476 / 112.211 / 137.369 | 2.525 / 2.161 / 2.056 / 2.525 | FAIL |
| 差值 | +16.4% | -14.1% | — | 略升 | 不可作为有效性能收益 |

注意：输出已错误，MTP 接受率与吞吐均可能被错误计算污染；修复数值后必须重测同口径 A/B。

## 指纹与产物
- 冻结库 `libq4layersplit_prod.so` SHA256 `e6f6c77dd93086ed35fce3e17ad37be2d41b6d5fc31095fa6078c182ff440294`
- overlay model.py SHA256 `67e8e69d901fdd40dc1e9b9480159d88a37cac6225a93048724d393b118757ab`（M>4 fallback）
- 远端证据目录 `/workspace/q4mono/prod_mono_1225/`：`base1220_bench.json`、`bench_exp_moe_m3.json`、`tokens_base1220.json`、`tokens_exp_moe.json`、`exp_server_numeric_fail.log`、`real_moe_layer0_r0_wrapper.log`
- `exp_mono_prod` 保留隔离，未污染 base1220 与 8117；当前 8117 health 200、8118 已停。

## 下一步（数值修复优先，不扩大范围）
1. 与生产 Triton 中间结果逐子段对齐（HC combine/mix、routed MoE、shared expert、求和顺序与 BF16 舍入），定位 66.9% exact 的来源。
2. 逐位通过单层与 40 层 `reference_exact` 后，再复测四项门禁与纯 Decode trace。
