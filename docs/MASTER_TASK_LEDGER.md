# 研发进度公开摘要（原 MASTER_TASK_LEDGER 公开版）

> 原完整研发台账包含超算账号、Slurm 作业编号、内部研发策略与试错排期，已转入私有研发主仓维护；本文仅保留对外的里程碑与验收摘要。详见 [OPEN_CORE_POLICY.md](OPEN_CORE_POLICY.md) 与 [CHANGELOG.md](../CHANGELOG.md)。

## 已完成并公开的里程碑

| 里程碑 | 状态 | 公开依据 |
| --- | --- | --- |
| Qwen4 海光 DCU（gfx936）BF16 TP2 生产基线 | 已验证 | 127.683 tok/s 单路生成；见 [BENCHMARK.md](BENCHMARK.md) |
| Mono Runtime v1 Pre-release | 已发布 | `v0.1.0-rc.1`（tag `a1ef5270` → `99dd54bc`），GitHub Pre-release 及发布包 |
| GEMV `mode=4` 候选 | 已验证候选（未默认接入生产） | 132.179 tok/s，reference exact；统计口径见集成分支 `evidence/20261226_gemv_moe_p0/REPORT.md` 与 [BENCHMARK.md](BENCHMARK.md) |
| Mono Runtime 独立 Graph 优化 | 已核验（净收益口径） | 优化收益约 0.78 ms/step（RCCL 12.46 → Host AR 11.68 ms/step 等口径；**不是**完整 40 层总耗时），详见 [ARCHITECTURE.md](ARCHITECTURE.md) 与 [BENCHMARK.md](BENCHMARK.md) |
| 文档体系收敛与授权边界 | 已完成（2026-12-26） | `README.md` / `README.en.md` / `CHANGELOG.md` / `LICENSE` / `NOTICE` / 六份核心文档 |

## 当前研发方向（摘要）

- 保持 BF16 精度路线（不依赖 INT8/FP8 量化替代），围绕低 M 带宽受限 GEMV 与高密度 MoE/矩阵块分工继续推进 132 → 150 → 200 tok/s 路线，详见 [ROADMAP.md](ROADMAP.md)。
- 未完成的兼容性与边界项如实公开在 [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) 与 [FEATURE_MATRIX.md](FEATURE_MATRIX.md)。
