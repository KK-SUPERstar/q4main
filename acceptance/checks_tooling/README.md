# checks_tooling

本目录存放本专项（A11 模拟器评估 / C05 一键验收 / C07 性能采集）的
Slurm 作业模板与作业台账，与共享的 `acceptance/g0g9` 运行逻辑隔离。

## Slurm 纪律（当前轮次）

- 分区只允许 `[REDACTED_CLUSTER]`；单作业 `--cpus-per-task=4 --mem=12G`，账号并发
  约 16 核，其他 Agent 同时在跑，本专项最多 1 个作业。
- **本轮不提交任何 GPU/DCU 作业**：模板内 `--gres=none`，不连真机端口，
  不加载正式模型权重。脚本与采集框架只在登录/CPU 节点做语法检查与
  `--dry-run` 编排验证。
- 每个作业日志必须记录 `git rev-parse --short HEAD`；pending 时轮询
  `squeue`，不重复投递；结束后 `sacct` 回读状态。
- Slurm 只是研发设施，绝不进入产品代码路径（`src/`、`runtime/`、`ops/`）。

## 文件

- `g_gate.sbatch`：未来授权真机窗口使用的一键验收作业模板。**本轮未提交**；
  真机窗口开启前需把 DCU 资源申请段从注释放开，并按 runbook 复核口径。

## 作业台账（提交后填写）

| 日期 | Job ID | 分区 | HEAD | 脚本 | 结果 | sacct 状态 |
|---|---|---|---|---|---|---|
| — | 本轮未提交 | — | — | `tools/g_gate/run_g_gate.sh --dry-run` | dry-run PASS/FAIL/SKIP 计数见报告 | — |
