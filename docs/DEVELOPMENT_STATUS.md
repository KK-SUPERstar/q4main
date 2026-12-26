# DEVELOPMENT_STATUS

## 当前研发状态总览（2026-12-26 更新）

- **正式生产基线**：**127.683 TPS**（TPOT 7.832 ms/token，BF16 / TP2 / MTP K=2 / 单并发 decode-only）。200 TPS 目标**尚未达成**。
- **已发布 Pre-release**：Mono Runtime v1 `v0.1.0-rc.1`（tag `a1ef5270` → 原始提交 `99dd54bc`，GitHub Pre-release，非生产稳定版）。40 层独立 Runtime Graph Host AR 相比 RCCL 净回收约 0.78 ms/step（0.7775 ms）；全模型 Mono Layer Entry moe-only 净收益约 0.8%，Mono 开关默认关闭。
- **已验证未转正候选**：Dense GEMV `mode=4` 全模型 A/B/A 达 **132.179 / 132.148 TPS**（同窗基线 127.381 / 127.377），`reference_exact`/`repeat_exact`/隔离门禁全过，候选归档未默认开启。
- **当前聚焦瓶颈**：Target Trace 中 MoE Fused（39.3%）与 Dense GEMV（24.7%）合计 63.9%；下一阶段不再横向堆叠零散候选开关，而是集中优化 MoE 小 M 合并访存与 Dense GEMV 精确 Dispatch，并以统一完整模型门禁验收。
- **主线与集成分支关系**：`main` 保持生产基线相关代码与文档；集成候选和最新算子候选代码/证据位于分支 `q4/mono-runtime-v1-production-integration-20261226` 与 tag `v0.1.0-rc.1`。

当前能力的详细五态划分见 [FEATURE_MATRIX.md](FEATURE_MATRIX.md)；路线图见 [ROADMAP.md](ROADMAP.md)；性能数据唯一口径见 [BENCHMARK.md](BENCHMARK.md)。

## 历史附录：2026-12-10 初始 bring-up 状态快照（历史记录，非当前状态）

以下原文保留自 2026-12-10（早期 CPU-only bring-up 阶段，tag `freeze-20261210-gfx936-runtime` / `gfx936-cpu-build-v1` 时期）：

Updated 2026-12-10 23:30 CST. Based on freeze-20261210-gfx936-runtime (1f1216f).

## Checkpoint
- repo: /public/home/scnlt6gwid/qwen4_vllm, branch main
- HEAD: 05dcde6 feat(gfx936): reproducible CPU-side op build + venv activation
- tag: gfx936-cpu-build-v1
- previous tags untouched (freeze-20261210-gfx936-runtime etc.)

## Established facts (measured, not assumed)
1. DTK 26.04 compiles for gfx936 on a CPU-only login node. No container needed.
2. Three op libs (gemv/moe/gdn) build reproducibly for gfx906, gfx928,
   gfx936 and multi-arch. Symbols exported, no missing dyn deps.
3. vLLM full python stack imports on CPU-only node: torch 2.10.0,
   vllm 0.32.0, vllm_fl. Solved by standalone CPython 3.10.22 + libmsgpackc.so.2.
4. All op sources live under ops/gfx906/; gfx936/ holds only artifacts,
   patches and docs. Same source, different --offload-arch.

## Blocked / open
- venv310 symlink still points at missing /usr/bin/python3.10. Use $Q4PY
  from activate_q4env.sh instead; do NOT rely on venv310/bin/python.
- libiso/ untracked in repo (GLIBCXX isolation libs from earlier stage).
- CU count / VRAM / RCCL version on gfx936: require powered-on GPU node.
- gfx936 op runtime correctness: requires GPU.

## Next steps in the mandated order
Step 1 (partially done): DTK confirmed. CU/VRAM/RCCL pending GPU power-on.
Step 2 onwards: all require real gfx936 cards.

## 2026-12-10 evening: Runtime Controller (new priority P1/P2)

Started the Runtime 流程控制专项 on the CPU cluster, per the new task list.

Added `runtime/q4runtime/`: state, proc, envcheck, hwcheck, evidence,
controller. Added `tools/q4ctl.py`.

Commits: 42909b6 (state+proc), d189948 (gitignore), 051c1bb (gates+evidence).
Tests: 33 passed on a GPU-less node.

Verified on the real node: env gate all green, weights 105.87 GiB complete,
no GPU visible so hardware gate correctly reports unavailable.

Open, not done: IPC diagnosis (7), GPU health/VRAM (8), SLURM integration (12).
All three need either a device or a real scheduler round trip.
