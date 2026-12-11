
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
