# Changelog

本文件记录面向使用者的重要版本、发布物与口径变更（遵循“当前态 / 候选态 / 历史快照”分离原则）。更早的日常研发流水账不在此逐条堆砌，详见 `docs/README.md` 与 Git 提交历史。

## Unreleased — 开源边界与双仓治理（2026-12-26）

- 明确双仓治理：私有研发主仓为唯一研发入口，本公开仓为审核后的单向发布出口（详见 `docs/OPEN_CORE_POLICY.md`）。
- 将内部交接原件、完整研发台账与内部环境标识从公开分支最新版本中移除或脱敏（保留文件名占位以避免死链，历史提交不改写）；原件仅归档于私有仓。
- 不改变任何自研算子、Mono Runtime 实现或生产配置代码逻辑。

## [Unreleased] — 2026-12-26 文档体系收敛与证据补齐（纯文档/证据变更）

- **未修改任何算子、Runtime 实现代码、生产配置或 Git 提交历史**，未删除任何原始实验记录。
- 统一首页 `README.md` 与新增 `README.en.md` 的三态性能展示：正式基线 **127.683 TPS**、已验证候选 **GEMV mode=4（132.179 / 132.148 TPS）**、研发目标 **200 TPS（未达成）**；历史 111.472 / 20.5 TPS 明确归入历史快照。
- 修正 `0.7775 ms` 表述：明确其为独立 40 层 Runtime Graph 中 **RCCL 12.46 ms/step → Host AR 11.68 ms/step 的净回收时间**，不是 40 层执行总耗时。
- 新增 `docs/BENCHMARK.md` 并修正 `evidence/20261226_gemv_moe_p0/REPORT.md`：
  - 明确 `tps_median` 的真实统计协议（3 个正式 prompt + 1 次首 prompt 复现行，`rows[:-1]` 取 `statistics.median`），非“4 个显示值取中位数”也非下中位数。
  - 修正 Row 1“候选多 1 次事件”的残留笔误：原始 JSON 证实 A1/A2/B1/B2 全部对应行事件数一致。
  - 区分 `tps`（decode-only，不含 TTFT）、`e2e_tps`（含 TTFT）、`tpot_mean_ms` 与纯速度阈值标志 `performance_pass`。
- 补齐 GitHub 集成分支缺失的复现与证据文件（纯新增、未覆盖任何已有文件）：原始 A1/A2/B1/B2 JSON、`gate_sweep.json`、跨请求隔离 JSON、微基准与 `r3_choice.json`、`scripts/run_window5.sh` 等复现脚本、`patches/d2f0d43-host-ar-timeout-guard.patch`、`gemv_opt.hip`，以及压测脚本快照 `scripts/bench_tpot_dist.py`。
- 新增核心文档 `docs/ARCHITECTURE.md`、`docs/QUICKSTART.md`、`docs/FEATURE_MATRIX.md`、`docs/ROADMAP.md`、`docs/KNOWN_LIMITATIONS.md`、统一导航 `docs/README.md`、分类索引子目录、`LICENSE`、`NOTICE`、`CHANGELOG.md`。
- 为过时文档加历史快照标识或更新当前说明：`BRANCH_README.md`、`docs/BRANCH_INDEX.md`（消除“无 Git tags”过时描述）、`packaging/RELEASE_NOTES.md`（不再以 20.5 TPS 为当前发布说明）、`docs/HARDWARE_MATRIX.md` 与 `docs/DEVELOPMENT_STATUS.md`（原 2026-12-10 无 GPU 登录节点记录归入历史附录）。

## [0.1.0-rc.1] — 2026-12-26（Pre-release，非生产稳定版）

- **Tag**：`v0.1.0-rc.1`（annotated tag 对象 `a1ef5270cd11884ac8279d02e15281ed4ee397eb` → 原始提交 `99dd54bc9f0079c7a70581287d1fa6613a9fa098`，通过原生 `git push` 推送，SHA 未重写）。
- **Release**：https://github.com/KK-SUPERstar/q4main/releases/tag/v0.1.0-rc.1 （`isPrerelease=true`, `isDraft=false`）。
- **发布包**：`q4_mono_runtime_v1_20261226.tar.gz`（351,596 字节，SHA256 `f178ff69b867ad942a11facf4519960e10fb14344030c6890fe66b749dcd04f2`），为 Mono Runtime 运行时覆盖包（不含权重/完整环境）。
- **Mono Runtime 独立 40 层验收**：30 GDN + 10 QSA、BF16、TP2 连续执行、多 Graph 切换、100 步 lockstep 压力测试通过；Host AR 与 RCCL 逐位一致（`neq=0`）；40 层 Graph 由 RCCL 12.46 ms/step 变为 Host AR 11.68 ms/step（净回收约 0.78 ms/step）。
- **默认关闭策略**：`Q4_MONO_RUNTIME=0`、`Q4_MONO_LAYER_ENTRY=0`、`Q4_FUSE_QSA_HC_PREP=0` 均为默认关闭；正式生产基线保持 **127.683 TPS**。

## 2026-12-26（Tag 之后的分支候选里程碑，位于分支 q4/mono-runtime-v1-production-integration-20261226）

- **Host AR 超时守护**（本地原始提交 `d2f0d43` 链）：后台线程轮询 Host AR 共享错误页，置毒通信器并让全 Rank fail-closed，禁止单 Rank 擅自切回 RCCL；Guard 默认关闭（`Q4_MONO_COMM_GUARD=0`）。
- **完整模型 Layer Entry moe-only + Host AR**：A/B/A 净收益仅约 0.8%，保持默认关闭；Gate-1 attn HC 融合因 exact 失败冻结。
- **Dense GEMV `mode=4` 无损候选**（本地原始提交 `9cd0683`；远端经 OAuth 文件同步的映射见 `evidence/20261226_gemv_moe_p0/GIT_PROVENANCE.json`）：全模型 A/B/A 实测 B1/B2 = **132.179 / 132.148 TPS**，对比同窗基线 A1/A2 = **127.381 / 127.377 TPS** 净增约 +4.77 TPS（+3.76%），精度与隔离门禁全过；候选归档，未默认开启。

## 2026-12-25 — 生产快照归档

- 建立归档分支 `archive/20261225-full-production-snapshot` 并补充 `docs/BRANCH_INDEX.md`、`BRANCH_README.md` 与上游溯源文档（其中“无 Git tags”仅描述 2026-12-25 审计时点状态）。

## 2026-12-20 — 历史基线 111.472 TPS（历史快照，非当前基线）

- 在 2×gfx936、BF16、TP2、MTP K=2 上达成 `111.472 tok/s`（TPOT 8.971 ms）阶段基线并合并入 `main`（基线锚点提交 `96a2ff4` 等）。该数字自后续优化（正式基线 127.683 TPS）达成后转为历史记录。

## Early v0.1（2026-12 中旬）— 历史快照 20.5 TPS

- 早期 48-token 基准约 `20.5 tok/s`（TPOT 48.5 ms），当时仅按单序列交付；对应原始发布说明已归档在 `packaging/RELEASE_NOTES.md` 的历史附录中。
