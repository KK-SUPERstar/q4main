# runK：NUMA 能力内化进 runtime；runL GDN 快路径未通过逐位门禁

日期：2026-12-18  
机型/负载：gfx936 双卡 TP2，Qwen4-35B-A3B BF16（FP32 GDN State、MTP K=2、8192 上下文、`max_num_seqs=1`），单用户 decode。

> 性能口径：关闭 `Q4_LEDGER_RECORD` 的干净 4×256-token 基准，与冻结参考 `bench_dist_07.json` 逐位一致；只计最终输出 token，草稿 token、TP2 两卡与并发总量不计入单用户 tok/s。

## 1. 结论

1. NUMA 绑核/绑内存已从外挂 `numactl`/官方参数实验，收敛为 **worker runtime 内建能力**（`tools/cluster_shim/q4_runtime_numa.py`），在 `WorkerProc.__init__` 早期按 `local_rank` 自动探测、绑定、反查校验；runK 与 runI 官方绑核等价，固化为默认基线。
2. `Q4_THREADS_PER_WORKER=16`（runJ）**无净收益**，且 worker 总线程仍约 96–99；线程上限只保留为诊断开关，不写死、不默认。
3. 残余约 2.1 ms 的 rank 间 host 偏斜在 CPU/membind 完全对称后仍稳定，归因 rank0 采样/IPC/调度控制面职责不对称，不再继续靠 NUMA 调整。
4. runL 的 GDN metadata 快路径（`q4_attn_fast.py`，默认关闭）**逐位不一致，已停用，不得合入基线**。
5. 账本修正：`--async-scheduling` 已在重叠 host 与 GPU，host 总量与 GPU 总量几乎掐齐；仅压缩 host 不足以破 100 tok/s。当前接受率下 100 tok/s 要求 step ≤ 21.5 ms，而 GPU 侧硬下限约 24–26 ms，单流估算上限约 82–88 tok/s；破 100 需要 GPU kernel/通信/接受率侧变化或 M>1 聚合批处理。

## 2. runI / runJ / runK 对比

| 轮次 | 机制 | tok/s（中位） | TPOT 均值中位 (ms) | e2e 中位 (s) | 逐位 |
|---|---|---:|---:|---:|---|
| runI | 官方 `--numa-bind-nodes 0 5`，不限线程 | 67.131 | 14.896 | 55.401 | 4/4 exact |
| runJ | runtime 注入 + `OMP=16` | 66.231 | 15.099 | 53.774 | exact |
| runK-1 | runtime 内化默认，无官方 NUMA 参数 | 66.236 | 15.098 | 53.373 | 4/4 exact |
| runK-2 | 同上复测 | 65.503 | 15.267 | 54.997 | 4/4 exact |
| runK-3 | 同上复测 | 67.05 | 14.914 | 53.927 | 4/4 exact |

runK 绑定反查（两 worker 启动最早期，threads=1）：

- TP0：node=0，cpus 0-15，membind=0x1，`numa_maps={'bind:0':1883,'default':29}`；
- TP1：node=5，cpus 80-95，membind=0x20，`numa_maps={'bind:5':1884,'default':27}`。

runK attn_build 约 TP0 9.65 ms / TP1 7.53 ms，残余偏斜约 2.12 ms。

## 3. runtime 内化设计

### 3.1 接入点

`vllm/v1/executor/multiproc_executor.py` 的 `WorkerProc.__init__`，在 `self.rank = rank` 之后、`WorkerWrapperBase(...)`（GPU context/权重/KV 分配之前）调用：

```python
try:
    from q4_runtime_numa import apply_worker_runtime_policy
    apply_worker_runtime_policy(
        local_rank,
        vllm_config.parallel_config.tensor_parallel_size,
    )
except Exception:
    logger.warning("q4numa runtime hook failed\n%s", traceback.format_exc())
```

不能用 `sitecustomize.py` 靠 `LOCAL_RANK` 环境变量判 rank：worker 进程没有该变量，进程名是 `VLLM::Worker_TP0/1`；rank 只能取自 `WorkerProc.__init__` 参数。`sitecustomize.py` 仅保留显式诊断线程 env 与实验模块加载，默认 no-op。

### 3.2 探测、绑定、反查

- 拓扑：`hy-smi --showtopo` 解析 `HCU[i] -> Numa Node`，失败回退 `/sys/class/kfd/kfd/topology/nodes/*/properties`（Hygon device_id 25376）。
- CPU：cgroup `cpuset.cpus.effective` 与 `os.sched_getaffinity` 交集，再与目标 node `cpulist` 相交；`sched_setaffinity` 覆盖 `/proc/self/task/*`。
- 内存：`libnuma` 不透明 bitmask（`numa_bitmask_alloc/setbit` + `numa_set_membind`，该函数 void 无返回值），随后 `numa_get_membind` + `numa_bitmask_isbitset` 反查恰好目标一位；`/proc/self/status` 的 `Cpus_allowed_list/Mems_allowed_list` 与 `/proc/self/numa_maps` 计数写日志。
- 兼容：若检测到外部（numactl 或官方参数）已把 CPU 与 membind 绑到目标，进入 `mode=compat-verify`，只校验、不重复绑，避免两套机制叠加。

### 3.3 开关

| 变量 | 默认 | 说明 |
|---|---|---|
| `Q4_RUNTIME_NUMA` | `1` | `0` 关闭，用于干净 A/B |
| `Q4_RUNTIME_NUMA_DRYRUN` | `0` | `1` 只打印 plan 与当前状态 |
| `Q4_RUNTIME_NUMA_STRICT` | `0` | `1` 绑定/反查失败直接 raise；默认 warning 降级 |
| `Q4_THREADS_PER_WORKER` | 空 | 仅诊断；设置后才写 OMP/MKL/OPENBLAS/TORCH 线程数 |

### 3.4 已知缺口（后续项，未在本分支完成）

- 钩子晚于 python/torch import：import 期约 1.3 GB 匿名页可能已落到其他 node。runK 抽查 TP0 匿名页约 49% 在 N0、TP1 约 47% 在 N5。要彻底本地化需把策略提前到 `worker_main` 入口，或绑后 `move_pages` 迁页；当前未做，因 runK 已与 runI 等价，收益不确定。
- 本分支基于远端 `main@ac8be852`（`q4/tp2-runtime-numa-runK`）。**运行树 `/root/q4runs/src-attn` 中实际打过钩子的 `production_overlay/vllm/v1/executor/multiproc_executor.py` 与 `tools/q4acc/stage_single100.py` PINS 改动尚未包含在本分支**：本地 `q4/tp2-single100-host-opt` 线（`35f6d63`）与远端 main 历史不同步，且本地 `/root/private_data/q4main` 未配置 git remote、工作区有大量 acceptance 产物脏文件，不能整仓推送。下一步应把该 overlay 差异与 PINS 原始 sha 单独整理成一个提交，再更新安装脚本，避免换机后只拷 `cluster_shim` 而没有调用点。

runK 运行树标识：`/root/q4runs/runK/single100.rZDfsCId`；启动脚本 `/root/q4runs/runK_launch.sh`、分阶段脚本 `/root/q4runs/runK_phases.sh`；ledger `ledger/step_tp{0,1}_pid*.jsonl`。

## 4. runL：GDN 单请求快路径失败记录（禁止采纳）

试验模块 `tools/cluster_shim/q4_attn_fast.py`，仅 `Q4_ATTN_FAST=1` 启用，`Q4_ATTN_FAST_DBG=<n>` 打印前 n 次原始 builder 字段用于对照。思路是单请求 spec decode（`num_reqs=1, num_actual_tokens=3, num_spec=2`）下把常量元数据（`spec_query_start_loc=[0,3]`、`spec_token_indx=[0,1,2]`、sequence mask）只写一次，每步仅更新 state row 与 accepted count，并跳过 `update_block_table` 的空 padding fill；任何形状不匹配或异常回退原实现，图捕获期间强制原路径。

首次 clean 256 即失败：

- `reference_exact=false`、`repeat_exact=false`，四轮首个差异 token 为 `[3,4,3,3]`；
- 中位 46.371 tok/s、TPOT 21.565 ms、min e2e 41.303 s；
- SpecDecoding 平均接受长度由 runK/runI 的约 2.25 降到约 1.36–1.52。

无 Python 异常与回退日志，说明快路径“跑通”但元数据语义/缓冲生命周期/`dataclasses.replace` 与原实现不等价。DBG 对照只确认了图捕获 warmup 期 `update_block_table` 的 want/got 相同，未拿到真实 decode 步字段（DBG 计数被捕获期消耗；且后续 DBG 重启出现 EngineCore `Executor failed`，未确认与补丁、残留进程还是内存压力有关）。

处置：runL 已停用，runM 由 runK 脚本去掉 `Q4_ATTN_FAST` 重启为干净基线（2026-12-18 11:16 `/health=200`，32-token 冒烟仅证明可生成，不作性能结论）。修复前不得开启、不得合入默认线。

## 5. 为什么只压 host 破不了 100 tok/s

runI/runK 的 CUDA event 账本（`_stamp()`）显示：TP0 452 个 m=3 full-cg decode 步，host_busy p50 31.22 ms（exec_host 23.8 + sample_host 7.4），step_wall 31.98 ms，step_gpu 31.89 ms，host_util≈97.6%、gpu_util≈99.7%，sample_end 到下一 exec_begin 等待 p50 仅 0.34 ms。`--async-scheduling` 已在重叠，旧“host 有大量空洞可靠 lookahead 隐藏”的前提不成立。

每步产出 token ≈ 31.98 / 14.896 ≈ 2.147（日志 mean acceptance length 约 2.25）。100 tok/s 在当前接受率下要求 step ≤ 21.5 ms；而 GPU 子区间 target 约 16.7 ms（TP1 约 20.8，含通信等待）、sample/propose/verify/draft 等合计后设备区间约 24–26 ms 量级，host 即使趋近 0 也只能到约 82–88 tok/s。

后续主项（按省时/风险比）：

1. 先修 runL 类元数据快路径的正确性，再谈其 host 收益；DBG 计数改为按“真实 decode 且非捕获”计数，避免 warmup 耗尽。
2. TP1 target 内约 3 ms all-reduce/通信等待：随 rank 偏斜缩小复测，必要时评估 DBO/通信重叠；R09 reduce 融合已端到端回退 2.44% 并回退，不重复同一路径。
3. target kernel 本体、copy/小 kernel 归并、sample/propose 结构等 GPU 侧项；任何候选独立开关、独立提交、可单独回退。
4. 若单流物理上限确认在 70–88 tok/s 区间，100+ 只能靠 M>1 聚合批处理（总吞吐口径，非单用户），需在验收前明确口径，不能用草稿 token 或两卡/并发总量冒充单用户。

## 6. 复现入口

- 启动：`/root/q4runs/runK_launch.sh`（runtime 默认开，无 `Q4_ATTN_FAST`，不传官方 NUMA 参数，不限线程）。
- 分阶段：`/root/q4runs/runK_phases.sh`（warm/diag/clean/final，RECORD 关闭）。
- 基准：`Q4_PORT=8117 python tools/q4acc/bench_tpot_dist.py --n 256 --reference /root/private_data/q4tmp/logs/bench_dist_07.json ...`（脚本默认端口 8101，必须显式覆盖）。
- 冻结参考：`/root/private_data/q4tmp/logs/bench_dist_07.json`。
- 注入过程留档：`provenance/inject_worker_numa.py`（写 overlay + stage PINS 原始 sha）、`provenance/patch_overlay_log.py`（把静默 except 改为 warning+traceback）。这两个是带集群绝对路径的一次性脚本，不是通用安装器；通用安装器待第 3.4 节缺口整理时提供。
