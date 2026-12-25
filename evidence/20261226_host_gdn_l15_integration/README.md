# Host P0 + GDN Strided + Mono L15 集成证据（2026-12-26）

## 结论

同一生产 overlay、TP2、BF16、MTP K=2、FULL_DECODE_ONLY、n=256 条件下完成重启 A/B/A：

| 配置 | TPS 中位 | TPOT 均值中位 | reference/repeat exact |
|---|---:|---:|---|
| Mono ON r1 | 127.323 | 7.854 ms | true / true |
| Mono OFF | 115.043 | 8.692 ms | true / true |
| Mono ON r2 | 127.325 | 7.854 ms | true / true |

ON 两次均值相对 OFF：TPS +10.68%，TPOT −9.64%。最终 ON 服务另通过 A→B→A→C→A 与客户端中断后顺序请求黑盒隔离，五次 A token/text/logprobs 全等，`logprob_max_abs_diff=0.0`。

## 重要口径

- Mono 库是在迁移实例上从 q4mono `exp-mono-l15` 同一 `moe_seg2_chain.inc`（SHA256 `41914792…a13ea`）和本机 DTK `hipcc` 同源码重建：`libq4layersplit_optl15_rebuild.so`，SHA256 `bc6c5f27…f660`。它不是旧实例原冻结二进制 SHA256 `5883654c…d216`，不能声称字节一致。
- `Q4_MONO_SEGMENTS=moe` 的生产钩子实际进入 `HybridMoE.run()`，该融合核包含 MLP HC combine/mix + routed MoE + shared expert；不是单独 routed GEMM。
- 本次没有启用 Attention HC 独立替换；历史 q4mono Gate4 已记录该独立段约慢 4%，不应把本结果解释为所有 HC 融合均已转正。
- 性能只认真实 API benchmark；理论回收量不与其他分支收益直接相加。

## 原始证据位置

完整 JSON、日志、跨请求脚本、源码移植补丁和 SHA256 清单位于迁移实例：

`/root/q4-release/evidence/20261226_host_gdn_l15/`

脱敏打包副本 SHA256：`21d681ed47bdb00b94b2a1a0886c08c7ac15482f9aca648f66fcf25b96a18738`。

大模型权重、完整 site-packages、Triton cache、pid、口令和大体积 tar 不在 Git 证据包内。
