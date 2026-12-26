# 研发交接说明（公开摘要版）

> 本文原为内部研发交接主文档，自 2026-12-26 起公开仓仅保留公开摘要；完整未脱敏原件与内部研发台账保存在私有研发主仓（`q4main-private`）中。公开仓脱敏前的历史版本仍保留在公开 Git 历史中（本仓不重写公开历史）。治理原则见 [OPEN_CORE_POLICY.md](OPEN_CORE_POLICY.md)。

## 当前公开基线与版本状态（请以这些文档为准）

- **正式生产基线**：127.683 tok/s（BF16 TP2 单路生成，已发布验收口径）。
- **已验证候选（未默认接入生产）**：GEMV `mode=4` 132.179 tok/s（reference exact）。
- **正式 Pre-release**：`v0.1.0-rc.1`（annotated tag `a1ef5270cd11884ac8279d02e15281ed4ee397eb` → 原始提交 `99dd54bc9f0079c7a70581287d1fa6613a9fa098`）。
- **下一阶段研发目标**：200 tok/s（保持 BF16，未达成，在私有仓推进）。

## 权威文档入口

- 架构与模块关系：[ARCHITECTURE.md](ARCHITECTURE.md)
- 性能数据、统计口径与证据：[BENCHMARK.md](BENCHMARK.md)
- 环境准备与 OpenAI 兼容服务部署：[QUICKSTART.md](QUICKSTART.md)
- 能力状态矩阵：[FEATURE_MATRIX.md](FEATURE_MATRIX.md)
- 路线图：[ROADMAP.md](ROADMAP.md) ｜ 已知边界与风险：[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)
- 文档总导航：[README.md](README.md)

## 验证纪律（公开保留）

1. 重复执行一致不等于质量正确：必须对照冻结参考输出做 `reference exact` 检查。
2. 单路生成 tok/s 不代表并发总吞吐；企业并发验收需单独压测。
3. 每项性能声明须能追溯到 `evidence/` 下的原始结果与 provenance 文件。
