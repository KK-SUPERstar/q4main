# Q4main 分支与版本索引（文档审计）

> **【2026-12-26 时点更新说明】** 本索引为 **2026-12-25** 全分支文档审计快照（其中 `main` 的 `111.472 tok/s` 与下表各分支状态均为该审计时点记录，**111.472 已非当前生产基线**）。自 2026-12-26 起：① `q4main` 已发布 tag `v0.1.0-rc.1`（Pre-release）与 Mono Runtime 发布包，下文“没有 Git tags”已过时；② 当前正式基线为 **127.683 TPS**，集成分支为 `q4/mono-runtime-v1-production-integration-20261226`，另有已验证候选 GEMV `mode=4`（132.179 / 132.148 TPS，未默认开启）。最新口径请阅读根 [README.md](../README.md)、[BENCHMARK.md](BENCHMARK.md) 与 [CHANGELOG.md](../CHANGELOG.md)。

审计日期：2026-12-25（Asia/Shanghai）。审计对象：`KK-SUPERstar/q4main` 全部分支与冻结标签。审计过程中未修改算法源码、未重写 Git 历史、未删除分支。

> 文档审计提交：main `095f7e8`（BRANCH_README）+ `706b481`（本索引初版）；q4/tp2-single100-host-opt `493894f`；q4/tp2-runtime-numa-runK `685173c`；q4/mono-l15 `27cff10`。下表的 tip commit 是审计时的**代码/性能基线 commit**（不含本次文档提交）。
>
> P0 阶段同步（2026-12-25 晚）：`q4/tp2-single100-host-opt` 新增 `3f1290cc`（q4_meta_fast v2）、`b75b31d1`（q4_input_fast）、`177f2cc7`（P0 报告/证据）、`b5793547`（README）；分支代码 tip `b75b31d12dffaabf8fef7b604280b5db466664c0`，文档 tip `b5793547d0037f582bf682a2482361cfb4d32222`。本索引相应补 P0 记录；main 源码未改。

## 1. 分支总览

| 分支 | 代码基线 commit（审计前 tip） | 父分支 / merge-base | 独有提交/差异 | 优化方向 | 关键性能 | 正确性 | 最终状态 | 推荐 |
|---|---|---|---|---|---|---|---|---|
| `main` | `96a2ff4f685164b2d0eec3c80f86f727181e9095` | 根分支 | 含 `47b77ee` R37 host-opt 入库及 `be4c869` 合并 | 宿侧 NUMA、host/head/GDN 快路径、copy 黑名单 | 111.472 tok/s / TPOT 8.971 ms | reference_exact/repeat_exact PASS；跨请求隔离未单列 | **PASS** | 生产稳定基线 |
| `q4/tp2-single100-host-opt` | `b75b31d12dffaabf8fef7b604280b5db466664c0`（P0 代码 tip；文档 `b5793547`） | main；审计基线 `96a2ff4f...`；P0 父提交 `c2b6d2e2...` | 早期 host-opt 已通过 `be4c869` 合并进 main；P0 新增 4 commits（`3f1290cc`、`b75b31d1`、`177f2cc7`、`b5793547`） | 2026-12-20 host-opt 线 + P0 metadata/input lookahead（单请求 MTP K=2 FULL Graph host 快路径） | P0 n=256：111.900 tok/s / TPOT 8.937 ms；host `exec_host_us` 11.581 ms（历史参考 13.256 ms） | P0 n=256：reference_exact=true、repeat_exact=true；跨请求隔离未单列（UNKNOWN） | **PASS（P0 正确性）/ 性能阶段目标未达** | P0 阶段基线；P1 从其继续，按阶段同步 main |
| `q4/tp2-runtime-numa-runK` | `7549d023f89eead2d44311b0e74cdbacecd004f1` | main；merge-base `2cd2c1071f02b08d55f921f5541ec0800832fa6e` | +5 commits（NUMA runtime 内化、runL 快路径、文档、provenance、许可证） | 把 NUMA 绑核/membind 内化到 WorkerProc runtime；runL 试图压缩 GDN metadata host 开销 | runK 66.236/65.503/67.05 tok/s；TPOT 15.098/15.267/14.914 ms；runI 67.131 | runK 4/4 exact vs 冻结参考；runL `reference_exact=false`、`repeat_exact=false`，首差 token [3,4,3,3] | **PASS（默认 runK） / FAIL（runL 实验）** | 归档为实验分支；runL 禁止开启 |
| `q4/mono-l15` | `3f1c2449b09927216221df277012a79468c50735` | main；父提交 `96a2ff4f685164b2d0eec3c80f86f727181e9095` | +7 commits（handoff、L15 gfx936 HC/GDN/MoE/Shared 源码、构建脚本、清单） | gfx936 BF16 Monokernel 第二核（HC MLP→MoE/Shared 融合）；L15 优化 exact routed `du_mma` | L15 111.577 tok/s / TPOT 8.962 ms；base1220 100.909；exact_l5 105.630 | 328 dumps DONE diff_files 0；6/6 token gate 0 logprob diff；reference_exact/repeat_exact true；跨请求隔离 PASS | **PASS**（`performance_pass=false` 仅绝对 e2e 阈值） | 下一版本候选；先补齐生产接线/测试/报告入库 |
| `q4/mono-l15` 对照实验 | q4mono `exp-mono-prod-117tok` | 源 q4mono commit `0365a5ed...`（父 `07ec1f1...`） | 错误 token 路径实验库 | 追求 117 tok/s | 117.476 tok/s / TPOT 8.512 ms | `reference_exact=false` 首差 45/10/3/45；`repeat_exact=true` | **FAIL** | 仅作实验成绩，禁止交付/合并 |

说明：`q4/tp2-single100-host-opt` 在 2026-12-25 早间审计时与 main tip 相同；当晚 P0 阶段新增 `q4_meta_fast.py` / `q4_input_fast.py` 及报告/README（见该分支 `BRANCH_README.md` §12 与 `evidence/20261225_p0_host/`），尚未合并 main，因此与 main 不再相同。`q4/tp2-runtime-numa-runK` 未以 Git merge 进入 main，其 NUMA runtime 能力后来在 main 的 R37 (`47b77ee`) 中独立入库并验证等价。

## 2. 冻结标签与版本索引

### 2.1 q4main 标签

截至 2026-12-25，`KK-SUPERstar/q4main` 的 `list_tags` 为空：**q4main 当前没有 Git tags**。所有冻结标签实际保存在本地/[REDACTED_HOST] `q4mono` 仓库；`q4main` 分支通过提交 SHA、文件 SHA256 与 `monokernel/evidence/` 清单建立对应关系。 **【2026-12-26 更新】：此状态已变更——现已发布 tag `v0.1.0-rc.1`（annotated tag `a1ef5270` → `99dd54bc`），见 [CHANGELOG.md](../CHANGELOG.md)。**

### 2.2 q4mono 冻结标签（真实来源）

| 标签 | 指向 commit | 类型 | 验证结果（有证据时） | 状态 |
|---|---|---|---|---|
| `exp-mono-exact-l0` | `41c2ad3dbfaa9424a094180bcd36fb303e5f0fb9` | 轻量 tag | 仅有提交说明（du_mma exact FlagGems 语义、router splitK CG/topk/shared）；未找到独立性能/正确性报告 | UNKNOWN（历史冻结，保留） |
| `exp-mono-exact-l2` | `22ce0b6f8e44905adb0207429fa29ce4050a0c8c` | 轻量 tag | 提交说明：HC up splitK-CG + BF16 gate rounding；MoE S2 down du_mma；未找到独立报告 | UNKNOWN（历史冻结，保留） |
| `exp-mono-exact-l5` | annotated tag `dae73741139618dc420a818b7fb0d50f9ab8d6fd` → commit `276f04df90fd455e77a40191a0b2e2ee53a85fae` | 注释 tag | 328 dumps EXACT；6/6 token gate；跨请求隔离 PASS；reference/repeat exact true；105.630 tok/s / 9.467 ms；冻结库 SHA256 `17119e10f1781ead882a70ac9dd23f98021aca20ed276099f43ab5a33591fc32` | **PASS（冻结正确性回退基线）** |
| `exp-mono-l15` | `4824363656cd3b1253b0e85791dc629edabcbae4` | 轻量 tag | 111.577 tok/s / 8.962 ms；328 dumps EXACT；6/6 token gate；跨请求隔离 PASS；库 SHA256 `5883654cc5a2347da9aa67591052837f054fe86550e912132ec9ff739cf9d216` | **PASS（当前最佳正确性通过版本）** |
| `exp-mono-prod-117tok` | `0365a5ed34027bb8d22bb4c33caa7bd9afc3e30f`（父 `07ec1f1deca890095ae09bea6cdcdd1b05a0d462`） | 轻量 tag | 117.476 tok/s / 8.512 ms；`reference_exact=false`（首差 45/10/3/45）；`repeat_exact=true` | **FAIL（实验成绩，禁止交付）** |

审计更正：旧 handoff 文本把 `exp-mono-prod-117tok` 写成 `07ec1f1`；实际 tag `refs/tags/exp-mono-prod-117tok` 指向冻结提交 `0365a5ed...`，`07ec1f1` 是其父实验代码提交。`exp-mono-exact-l5` 是唯一 annotated tag；其余为轻量 tag。

### 2.3 其他冻结参考

| 参考 | 值/位置 | 状态 |
|---|---|---|
| main 历史 Greedy 基线 `final1.json` | 111.472 tok/s / TPOT 8.971 ms，`evidence/20261220/results/final1.json` | PASS（正确性通过，唯一合法历史最高中位数） |
| release-20261220 包 | `q4-release-20261220.tar.xz` SHA256 `196d3c8af980f4effe17f3d5769117729294e8bc0c456e9d87ed96ffca5ef80d` | 稳定发布件 |
| exact_l5 冻结证据包 | `Q4_monokernel_exact_l5_evidence_1225.tar.gz` SHA256 `67f7e1c87803b0cab21b7b278f0ebaae32680c8d9df341fb15c5f22ca48580c9` | PASS 证据 |
| l15 冻结证据包 | `Q4_monokernel_exact_l15_evidence_1225.tar.gz` SHA256 `22e8492bce1da9acef07e155439eaca12219e1f550cb502cabbf3fdd75c2f387` | PASS 证据 |
| 本地完整归档 | `q4mono_handoff_full_20261225.tar.gz` SHA256 `454c62f28d4cba464d05a51d149db2c00b0f543170a988a5ad8f05465fb6cafb` | 备份 |
| P0 host 阶段参考（非冻结 tag） | `q4/tp2-single100-host-opt` 代码 `b75b31d12dffaabf8fef7b604280b5db466664c0`，文档 `b5793547d0037f582bf682a2482361cfb4d32222`；`evidence/20261225_p0_host/` | PASS（正确性，n=256 exact/repeat）；111.900 tok/s / 8.937 ms；`exec_host_us` 11.581 ms；host 目标未达，GPU-bound |
| P0 原始生产 JSON（外部 SHA256 记录） | `baseline_clean_off_256` `f4cd9380...`、`p0_meta_v2_256` `587f8fc8...`、`p0_input_256` `c091e104...`、`p0_full_host_128` `b6e28ccb...`；完整哈希见 `results_summary.json` | 证据索引（原始文件在集群 results/） |

## 3. 失败实验与证伪依据（保留，避免重复）

| 实验/候选 | 结果 | 证据 |
|---|---|---|
| MonoKernel 117.476 tok/s 快速路由 | `reference_exact=false` 首差 45/10/3/45；117.476 tok/s / TPOT 8.512 | `exp-mono-prod-117tok`、exact_l5 报告 §4.1；禁止作为交付/基线 |
| runL GDN 单请求 metadata 快路径（`q4_attn_fast.py`, `Q4_ATTN_FAST=1`） | `reference_exact=false`、`repeat_exact=false`，首差 token [3,4,3,3]；46.371 tok/s / TPOT 21.565 ms；接受长度 2.25→约 1.36–1.52 | `q4/tp2-runtime-numa-runK:docs/host-opt/2026-12-18-runtime-numa-runK-attnfast-runL.md`；默认关闭，根因未完全定位 |
| QSA 短上下文直通 | `reference_exact=false` | main README / `evidence/20261220` |
| HC HIP 候选 | `reference_exact=false` 且 47 tps | main README / `evidence/20261220` |
| 追加点算子 copy 黑名单 | 107.112 tok/s，无收益 | main README / `evidence/20261220` |
| `NCCL_PROTO=LL/ALGO=Ring` | 110.699 tok/s，无收益 | main README / `evidence/20261220` |
| 自写 Triton argmax | 166 µs vs `torch.max` 65 µs | main README / `evidence/20261220` |
| MTP K=1 / K=3 | 75.495 / 103.197 tok/s，均劣于 K=2 111.472 | main README / `evidence/20261220` |
| MoE tile 其他配置 | 均 ≤ 默认 849.6 µs，diffmax=0 | main README / `evidence/20261220` |
| runJ `Q4_THREADS_PER_WORKER=16` | 66.231 tok/s，无净收益，线程仍 96–99 | `q4/tp2-runtime-numa-runK` 文档 §2 |
| 历史 `next_v9`/四开关复现 | `reference_exact=false` 首差 [91,6,5,91]，实测 114.240 tok/s（未复现 135.442）；`Q4_FUSED_B=0` 首差变 [160,10,5,160]、120.444 tok/s；`Q4_MOE_B=0` 首差 [57,78,3,57]、105.166 tok/s | `Q4_history_perf_audit_1225.md` §2 |
| 生产污染树 106.877 tok/s | `reference_exact=false` 首差 [44,22,3,44] | `Q4_history_perf_audit_1225.md` §1–2 |
| 历史 `moeb_tp2_v1` 154.368 tok/s | `reference_exact=false` 首差 token 40 | `Q4_history_perf_audit_1225.md` §1 |
| l15 已否决局部候选（l16/l18/l19/l21/l25/l27/l32/l33，及 S2 Phase A 融合、top-k 分散、shared 映射等） | 单层收益 ≤2 µs 或负收益；不进入交付 | `Q4_monokernel_exact_l15_1225.md` §2、`Q4_fullchain_profiling_l15_1225.md` §4 |

## 4. 审计发现与文档约束

1. **分支 README 已统一**：四个分支均新增根目录 `BRANCH_README.md`，均覆盖来源、优化目标、修改内容、环境、性能、正确性、构建运行、已知问题、最终状态、回滚方式十项。
2. **tag 现状**：q4main 无 tag；冻结 tag 在 q4mono，已在 §2 建索引；未创建/删除/移动任何 tag。
3. **q4/mono-l15 源码一致性审计**：`mono_layer_split.hip`、`hc_seg.inc`、`moe_seg2_chain.inc` 的 GitHub blob SHA256 与 L15 本地/清单完全一致；`mono_runtime.cuh`（GitHub `2d66a4ef...` vs 本地 `26758e79...`）与 `gdn_seg1_m_chain.inc`（GitHub `a0d49214...` vs 本地 `af018d5d...`）仅差文件末尾 1 个换行（1 byte），`diff` 无任何代码行差异。未修改源码，记录为已知清单偏差，见该分支 `BRANCH_README.md` §8。
4. **q4/mono-l15 尚未入库项**：当前分支只含 handoff/docs + src + build script + 清单；生产接线 `q4_mono_hybrid.py`/`vllm_weight_alias.py`、测试程序以及完整报告仍在本地 q4mono/证据包，需后续按原任务补齐。
5. **性能口径不得混用**：所有数据均来自真实测试证据；失败实验保留在 §3，不能因吞吐高而升级为基线；`tps_median` 与 `performance_pass` 分离说明。
6. **P0 阶段结果**：分支已载入真实源码/报告/README/证据摘要（commit `b75b31d1`、`177f2cc7`、`b5793547`）；同进程 `q4_meta_fast` A/B 使 `attn_metadata` 3.800→0.766 ms、`exec_host_us` 12.710→11.986 ms；加 `q4_input_fast` 后 `prepare_inputs` 1.583→0.365 ms、`exec_host_us` 11.581 ms；但 `step_gpu≈19.06 ms` 仍 GPU-bound，`n=256` TPS 111.900（基线 110.971），未达 10.625 ms host 目标与 200 tok/s。

## 5. 推荐使用顺序

1. 生产稳定：`main`（111.472 tok/s，双门禁通过）。
2. 当前阶段基线：`q4/tp2-single100-host-opt` P0（正确性双门禁 PASS，111.900 tok/s / 8.937 ms，host `exec_host_us` 11.581 ms；GPU-bound 未达 200 tok/s，按 P1→P2→P3 继续）。
3. 下一候选：`q4/mono-l15`（111.577 tok/s，双门禁 + 跨请求隔离通过；先补生产接线/测试/报告）。
4. 回退正确性：`q4mono` tag `exp-mono-exact-l5`（105.630 tok/s，冻结库 SHA256 `17119e10...`）。
5. 历史参考：`q4/tp2-runtime-numa-runK`（runK NUMA 默认能力；runL 禁开）。
6. 禁止：117.476 tok/s 实验路径作为交付；`Q4_ATTN_FAST=1` 在修复并通过完整门禁前启用。

## 6. P1 GDN Strided 增量索引（2026-12-26 补记）

| 分支 | 基线/提交 | 方向 | 实测结果 | 正确性 | 状态与推荐 |
| --- | --- | --- | --- | --- | --- |
| `q4/tp2-single100-gdn-strided` | 父基线 `b5793547d0037f582bf682a2482361cfb4d32222`；发布 tip `da29bc83b17a4a56ceab3a6257a8176fdfd6b424`；完整证据归档 tip `a52628976ad43bc7c0f67572733db7b1ff01bca8` | GDN 非连续 q/k/v/a 直读，减少 copy/concat 中间 kernel | 小样本 ON 均值 114.593 TPS / 8.727 ms，OFF 111.304 / 8.985 ms；约 +2.96% TPS、−2.87% TPOT；0.55 ms/step 为按 2.125 有效 token/步的换算估计 | 有效 on/off/反向 on 的 reference/repeat exact 均 PASS；合成等价 PASS；跨请求隔离和 profiler 归因未完成 | **EXPERIMENTAL**：方向有效，先补隔离/profiler/Host+GDN+L15 集成；不继续局部微调，不替代生产稳定基线 |

失败证据保留：`single100.4K9yqHnx` 因 state 循环索引错误导致 `reference_exact=false`，其 142.452 TPS 为无效数据；`single100.LZSuKy7V` 因 FULL Graph launch 参数不匹配启动失败。完整源码、原始 JSON、失败日志、SHA256 与回滚文件位于该分支 `release_snapshots/20261225/`、`evidence/20261225_p1_gdn_strided/full_snapshot/`，根 README 见 §13。

Host P0 + GDN Strided + Mono L15 集成分支尚未建立；当前 GDN 分支不含 q4mono L15 `.so`，不能标记为集成完成。
