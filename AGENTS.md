**主 Agent 交接入口：先读 docs/HANDOVER_MASTER.md（2026-12-11 交接）。**

# AGENTS.md — Qwen4-35B-A3B / BF16 TP2 全局研发总纲

本文件是长期约束，不随单轮汇报变化。任何新指令默认**增量补充**，不替换本文件，
除非用户明确要求取消或修改。任务状态一律看 `docs/MASTER_TASK_LEDGER.md`。

## 1. 目标

在零 GPU/DCU 的 Slurm CPU 集群上完成全栈优化，使 Qwen4-35B-A3B 在海光 gfx936 BW
双卡 / DTK 26.04 / vLLM FlagOS / BF16 TP2 上一次上机通过 17 项准入与 G0-G9 验收。

- 正式目标：单用户 100 Token/s（10 ms/token）
- 挑战目标：单用户 200 Token/s（5 ms/token）
- 单用户速度与多用户聚合吞吐必须分开统计；TP2 两卡协同跑同一请求，**禁止乘二**

## 2. 三阶段总纲（持续有效）

| 阶段 | 内容 | 状态 |
|---|---|---|
| A | 基础设施：环境、ABI、编译链、权重清单、验收框架 | 基本完成 |
| B | 底层算子与模型深度优化：MoE / GEMV / Graph / 融合 / MTP / 通信 | 进行中 |
| C | 集群最终验收 + 一次真机 G0-G9 | 未开始 |

## 3. 资源与纪律（硬约束）

1. `GPU/DCU = 0`，全部 `--gres=none`；编译放 CPU 节点；同算子多候选合并一次作业或数组，不空闲占卡。
2. 不连接 [REDACTED_PORT]，未经用户授权不开真机。
3. `main` 单分支，按专项提交；旧仓只读保留；不打最终验收 Tag，除非用户明确要求。
4. 不创建、不派发、不恢复任何子 Agent 或 Organizer（2026-12-11 起）。Slurm Job Array
   与多进程/多线程并行不受此限：计算资源与 Agent 调度是两件事。
5. 禁止虚增性能：不降精度、不裁计算、不统计草稿 token、不混淆聚合吞吐、不把仿真当实测、
   不用排除目录冒充全项目通过。
6. 禁止用 `external_weight_memory` 虚拟登记驱动占用；禁止静默下调 `gpu_memory_utilization`；
   禁止修改框架全局默认值来绕开准入。
7. 不因检查点、会话中断或阶段报告宣布研发完成。

## 4. 状态口径（四态，不得混用）

`CPU 已验证` / `仿真预测` / `未开始` / `待硬件验证`

硬件专属项一律记 `待硬件验证`，不得记 PASS。

## 5. ABI 与显存基线

- ABI 冻结：Apptainer + 固定 libstdc++ + DTK 26.04 + aillvm clang-18，见 `docs/ABI_FREEZE.md`。
  裸节点兼容研发已停止。
- 显存：`gpu_memory_utilization = 0.92` 为 BW 双卡初始候选；0.95 仅作历史基线保留，
  不提高、不静默降级。逐字节口径见 `acceptance/g0g9/vram_bytes.py`。
- 权重基线：105.842 GiB 检查点（33 分片实测），每卡常驻 52.921 GiB（TP2 + PLE 词表分片）。
  旧值 33.082 GiB 已作废（漏算 PLE n-gram 表）。

## 6. 台账规则

1. 唯一台账：`docs/MASTER_TASK_LEDGER.md`。任何新专项先入台账再开工。
2. 已完成项保留 Commit / 作业号 / 测试结果，不重复研发。
3. 部分完成项写清剩余内容，不按“整体未完成”重做。
4. 被新证据否定的结论进“作废与修订”区，保留原值与日期，不删历史。
5. 每轮汇报必须同步更新台账，不得只报当前专项。
6. 会话压缩、预算中断、Agent 重启后，先读 `AGENTS.md` + 台账恢复上下文。

## 7. 已知事实（避免重复踩坑）

- 裸节点 + 固定 libstdc++ 补不了 glibc（4/7 失败，无 GLIBCXX 项）。
- 容器自带 GLIBCXX 只到 3.4.30，`vllm_fl._C` 需 3.4.32。
- 计算节点逐条 `apptainer exec <sif>` 要解包到 `/tmp`，实测 `no space left on device`；
  必须复用已建 sandbox `q4sandbox`。
- `acceptance/g0g9/tests_rootlegacy_0121/` 文件 root-owned，删不掉，只能归档 + 映射排除。
- 驱动常驻 4.31 GiB 无归属进程、不可回收，已体现在 `free` 里，**不得二次扣除**。
- 实测带宽锚点：HBM copy 1.35 TB/s、`hc_combine_norm` 1.22 TB/s、lm_head GEMV 1059.4 GB/s。
  任何模型不得假设超过这些值的有效带宽。
