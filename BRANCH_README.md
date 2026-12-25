# BRANCH_README — q4/tp2-runtime-numa-runK

## 1. 来源

- 父分支：`main`（实际 Git merge-base：`2cd2c1071f02b08d55f921f5541ec0800832fa6e`；分支文档记载基于远端 main@ac8be852，该 SHA 不在当前 q4main 历史中）。
- 当前 tip：`7549d023f89eead2d44311b0e74cdbacecd004f1`。
- 独有提交：`55e4c79`（runtime NUMA 内化）、`f5c8980`（runL GDN 快路径 WIP，默认关）、`6d0cc00`（runK/runL 文档）、`8226239`（WorkerProc 注入 provenance）、`7549d02`（libstdc++ 许可证）。
- 关联标签：无（q4main 无 Git tags；历史冻结标签见 main `docs/BRANCH_INDEX.md`）。

## 2. 优化目标

- 主目标（runK）：把外部 `numactl`/官方 `--numa-bind-nodes` 收敛为 worker runtime 内建能力，消除 TP2 两个 rank 的 NUMA 偏斜，预期与 runI 等价并固化默认基线。
- 次目标（runL，实验）：压缩单请求 GDN metadata 构建的 host 开销，尝试突破单流吞吐；该路径未通过正确性门禁。

## 3. 修改内容

- `tools/cluster_shim/q4_runtime_numa.py`：在 `WorkerProc.__init__` 早期按 `local_rank` 读取 HCU NUMA 拓扑（`hy-smi --showtopo`，回退 KFD sysfs），与 cgroup cpuset 取交集，`sched_setaffinity` + `libnuma` `numa_set_membind`，并用 `sched_getaffinity`/`numa_get_membind`/`/proc/self/numa_maps` 反查；已有外部绑定时走 `compat-verify`，不重复绑定。
- `tools/cluster_shim/q4_attn_fast.py`：runL 单请求 spec-decode GDN metadata 快路径（仅 `Q4_ATTN_FAST=1` 启用，默认关闭；失败实验保留）。
- `tools/cluster_shim/sitecustomize.py`、`provenance/inject_worker_numa.py`、`provenance/patch_overlay_log.py`、`tools/cluster_shim/README.md`、`docs/host-opt/2026-12-18-runtime-numa-runK-attnfast-runL.md`、`libs/gcc13` 许可证文件。
- 未修改模型/算子数值算法；runL 是唯一数值行为变更且默认关闭、未合入基线。

## 4. 环境配置

- 硬件/模型：gfx936 双卡 TP2，Qwen4-35B-A3B BF16（FP32 GDN state），MTP K=2，8192 上下文，`max_num_seqs=1`，单用户 decode。
- 软件版本：分支文档未逐项记录 DTK/PyTorch/vLLM 精确版本；项目公共口径为 DTK 26.04 / Python 3.10.22 / torch 2.10.0 / vLLM 0.32.0（见 `docs/ABI_FREEZE.md`、`HARDWARE_MATRIX.md`）。
- 运行注入：通过 `PYTHONPATH` 导入 `cluster_shim`，并在 `vllm/v1/executor/multiproc_executor.py` 的 `WorkerProc.__init__` 中 `self.rank = rank` 之后调用 `apply_worker_runtime_policy`。环境变量：`Q4_RUNTIME_NUMA` 默认 `1`，`Q4_RUNTIME_NUMA_DRYRUN` 默认 `0`，`Q4_RUNTIME_NUMA_STRICT` 默认 `0`，`Q4_THREADS_PER_WORKER` 默认空（仅诊断）。

## 5. 性能结果

口径：关闭 `Q4_LEDGER_RECORD` 的干净 4×256-token 基准，只计最终输出 token（草稿 token、双卡、并发不计入单用户 tok/s），与冻结参考 `bench_dist_07.json` 逐位比较；TTFT 未在分支文档中单列（UNKNOWN）。

| 轮次 | tok/s（中位） | TPOT 均值中位 ms | e2e 中位 s | 正确性 |
|---|---:|---:|---:|---|
| runI（官方 numa-bind） | 67.131 | 14.896 | 55.401 | 4/4 exact |
| runJ（runtime + OMP=16） | 66.231 | 15.099 | 53.774 | exact（无净收益） |
| runK-1 | 66.236 | 15.098 | 53.373 | 4/4 exact |
| runK-2 | 65.503 | 15.267 | 54.997 | 4/4 exact |
| runK-3 | 67.050 | 14.914 | 53.927 | 4/4 exact |
| **runL（`Q4_ATTN_FAST=1`）** | **46.371** | **21.565** | min e2e 41.303 | **FAIL** |

- runK attn_build 约 TP0 9.65 ms / TP1 7.53 ms，残余 rank 偏斜约 2.12 ms；绑定反查 TP0 node0/CPU 0-15/membind 0x1，TP1 node5/CPU 80-95/membind 0x20。
- runL 四轮首个差异 token [3,4,3,3]，SpecDecoding 平均接受长度由约 2.25 降至约 1.36–1.52。
- 分支文档推算：当前接受率下 100 tok/s 要求 step ≤21.5 ms，而 GPU 硬下限约 24–26 ms，单流上限约 82–88 tok/s；仅压 host 不足以破 100。

## 6. 正确性结果

- runK：4/4 与冻结参考 `bench_dist_07.json` 逐位一致（reference_exact 口径 PASS）；分支文档未单列 `repeat_exact`、跨请求隔离与生产 token gate 结果，标记 **未记录/UNKNOWN**。
- runL：`reference_exact=false`、`repeat_exact=false`，首差 token [3,4,3,3]；无 Python 异常/回退日志，根因尚未完全定位（疑 metadata 语义/缓冲生命周期/`dataclasses.replace` 不等价）。禁止启用。
- 数值容差口径：token/逐位一致；未定义独立 atol/rtol 容差。

## 7. 构建与运行

- 无独立二进制构建；Python 注入层直接随 `PYTHONPATH` 加载。接入点（分支文档 §3.1）：

```python
try:
    from q4_runtime_numa import apply_worker_runtime_policy
    apply_worker_runtime_policy(local_rank, vllm_config.parallel_config.tensor_parallel_size)
except Exception:
    logger.warning("q4numa runtime hook failed\n%s", traceback.format_exc())
```

- 运行/复现（集群记录路径，非通用安装器）：`/root/q4runs/runK_launch.sh`、`/root/q4runs/runK_phases.sh`；基准 `Q4_PORT=8117 python tools/q4acc/bench_tpot_dist.py --n 256 --reference /root/private_data/q4tmp/logs/bench_dist_07.json ...`。
- 控制：`Q4_RUNTIME_NUMA=0` 关闭；`Q4_RUNTIME_NUMA_DRYRUN=1` 只打印 plan；`Q4_RUNTIME_NUMA_STRICT=1` 失败即 raise；`Q4_ATTN_FAST` 必须保持 0/未设置。

## 8. 已知问题

- NUMA hook 晚于 Python/torch import：import 期约 1.3 GB 匿名页可能先落到其他 node（runK 抽查 TP0 约 49% 在 N0、TP1 约 47% 在 N5）；提前到 `worker_main` 或 `move_pages` 未做。
- 分支文档 §3.4 记录：`production_overlay` 的 WorkerProc hook 与 `stage_single100.py` PINS 覆盖尚未在本分支完整包含，provenance 脚本是带集群绝对路径的一次性脚本，不是通用安装器。
- runL 根因未完成；DBG 计数在 warmup/图捕获期被消耗，后续 DBG 重启出现 EngineCore `Executor failed`（与补丁/残留进程/内存压力的关系未确认）。
- runK 未包含独立跨请求隔离/token gate 记录；无 tag 冻结。
- 本分支未直接 merge 进 main；其 NUMA 能力后来在 main 的 `47b77ee` 独立入库。

## 9. 最终状态

**PASS（runK 默认路径，与 runI 等价且逐位通过）；FAIL（runL 实验路径，默认关闭且禁止启用）**。

## 10. 回滚方式

- 关闭 NUMA runtime：`Q4_RUNTIME_NUMA=0`（或移除 WorkerProc hook）。
- 确保 runL 关闭：`Q4_ATTN_FAST=0` / 不设置。
- 代码回滚：回到 merge-base `2cd2c1071f02b08d55f921f5541ec0800832fa6e` 或 main `96a2ff4f685164b2d0eec3c80f86f727181e9095`；分支 tip `7549d02` 保留实验记录。
- 冻结参考：`bench_dist_07.json`；无独立动态库产物校验值；未创建/修改 tag。
