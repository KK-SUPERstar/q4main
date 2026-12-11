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

## 8. 超算集群使用及并行研发规范（2026-12-11 用户补充，强制）

### 8.1 集群定位
将超算集群作为数学驱动研发、底层算子编译、性能仿真、自动化测试及架构寻优的高性能计算平台。
Slurm 属于研发基础设施，不属于推理引擎生产功能，不得将生产运行时强制依赖 Slurm。

### 8.2 资源分工与使用
- 登录节点：仅 SSH、Git、源码编辑、作业提交及轻量检查。
- Slurm CPU 计算节点（[REDACTED_CLUSTER]）：所有重型编译、数学求解、仿真、Optuna 搜索及大规模测试。
- GPU/DCU=0 硬性约束：显式申请 --gres=none，检查实际 AllocTRES，清空 CUDA/HIP/ROCR 可见设备变量（环境变量仅辅助防护，不替代 Slurm 隔离）。
- 不连接 [REDACTED_PORT]，未经用户授权不得申请 GPU/DCU 资源。

### 8.3 并行研发
- 由唯一主 Agent 负责所有技术决策、源码研发及结果分析；允许同时提交多个独立 Slurm 计算作业，不创建子 Agent。
- 充分利用：多核编译、CP-SAT 并行搜索、Z3 独立证明、SimPy 多场景仿真、SALib 样本评价、Optuna 多 Worker、Hypothesis/pytest 并行测试、Slurm Job Array 候选实验。
- 有依赖关系的任务使用 Slurm dependency 机制组织；相互独立的任务无需等待前一作业结束即可提交。
- 资源建议（起始配置非配额结论）：单算子编译 4 核；批量编译/全模型 CPU 差分/Optuna 16 核；CP-SAT/SimPy/SALib/Hypothesis 8 核；Z3 4 核。
- 限制 OpenMP/MKL/OpenBLAS/PyTorch/求解器线程数：进程数 × 每进程线程数 ≤ 实际申请 CPU。
- 通过 sacct/sstat 记录真实计算时间、TotalCPU、MaxRSS；按任务实测选择 CPU 规模，禁止盲目申请大核数单线程任务。

### 8.4 环境继承与存储
- 复用已验证的 Python 3.10（Q4PY）、DTK 26.04、aillvm clang-18、Apptainer 1.3.4、vendor/pylibs 数学工具与 activate_q4math.sh；不得无故重建容器/升级工具链/覆盖环境。
- 非交互式 Slurm 脚本显式 module load apps/apptainer/1.3.4；TMPDIR=$HOME/q4tmp/$SLURM_JOB_ID。
- 每个作业独立临时/构建/结果目录；以 JobID、Git Commit、候选编号区分产物；提交前冻结输入源码（只读快照或独立构建目录，不建新分支）。
- 多作业禁止同时修改同一生产源码、构建产物及研发台账；多节点 Optuna 不得无保护并发写共享 SQLite。
- 禁止重复复制百 GB 权重（复用只读共享权重）；不得删除历史有效产物及实验数据库。
- SSH 断开后先查原作业状态再决定是否重提；禁止无限轮询与无进展重复计算。

### 8.5 作业管理
所有重型任务使用可重复执行的 sbatch 脚本，每个任务记录：作业 ID、CPU/内存申请量、输入源码 Commit、完整命令、环境指纹、参数与随机种子、stdout/stderr 日志、退出码、资源统计。支持失败恢复、检查点、超时控制。

### 8.6 上机前目标
GPU/DCU=0 前提下完成尽可能多的研发、编译、数学建模及验收准备；硬件相关未知量标记 UNMEASURED 并备好真机验收脚本；最大限度减少正式上机后的反复调试。

## 9. 代码质量门禁（2026-12-11 用户补充，强制自动化）

### 9.1 根因（同类错误≥2次的自动化防护依据）
- Z3/Python 脚本多变量定义遗漏（NameError×2）→ 提交前必须语法+导入+冒烟检查；
- PowerShell→ssh→bash 三层嵌套引号（×4）→ 源码修改一律上传脚本文件执行，禁止内联复杂引号；
- 多文件上传内容错乱（×1）→ 上传后必须 SHA256 双侧核对；
- 测试参数顺序/签名错误（×3）→ 生产 Patch 必须隔离副本干跑 + 接口冒烟。

### 9.2 统一入口 tools/preflight.py
所有 Python/Shell 变更、Slurm 提交、生产部署、Z3 证明前必须通过：
`$Q4PY tools/preflight.py <mode> [targets...]`
模式：py（语法+未定义名+导入冒烟）、shell（bash -n+ShellCheck）、
upload（本地/远端 SHA256 核对）、patch（隔离副本干跑+锚点唯一性+幂等）、
z3（先证前提 SAT 再证反例 UNSAT）、submit（py+shell+结果目录绑定预检）。

### 9.3 工具链
Ruff（未定义名/语法/轻量 lint）与 ShellCheck 离线部署 vendor/wheels；
Pyright/clang-tidy 按 DTK 环境可用性启用；不可用项用 py_compile+ast 兜底并如实记录。

### 9.4 结果目录
每个作业结果目录绑定 JobID + git_sha + 输入文件 SHA256，禁止旧 JSON 冒充本轮结果。

### 9.5 纪律
同类错误连续两次：必须根因分析 + 自动化防护，禁止无限试错。
数学驱动研发、R01～R11、30 项整改、历史任务全部继续有效。
