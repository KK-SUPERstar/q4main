# cluster_shim

随 `serve_single100.sh` 的 `PYTHONPATH` 注入的节点侧运行时工具（不进模型权重、不改进程外调度）。

## q4_runtime_numa.py（runK 起默认启用）

TP worker 的 NUMA/CPU 亲和与内存策略内建能力。接入点是 vLLM `WorkerProc.__init__`
中 `self.rank = rank` 之后、`WorkerWrapperBase(...)` 与 GPU context/权重/KV 分配之前：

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

- 拓扑：`hy-smi --showtopo`，失败回退 KFD sysfs（Hygon device_id 25376）。
- 绑核：当前 cpuset 与目标 node `cpulist` 交集；`os.sched_setaffinity` 覆盖所有任务。
- 绑内存：libnuma 不透明 bitmask API + `numa_set_membind`（void 返回），
  再用 `numa_get_membind`/`numa_bitmask_isbitset` 反查；`/proc/self/status`、
  `/proc/self/numa_maps` 计数写入 server.log。
- 兼容：检测到已被 `numactl` 或官方 `--numa-bind --numa-bind-nodes` 绑好时
  只打印 `mode=compat-verify`，不重复绑；两套机制不同时改亲和。

开关：

| 环境变量 | 作用 |
|---|---|
| `Q4_RUNTIME_NUMA=0` | 关闭（A/B 对照） |
| `Q4_RUNTIME_NUMA_DRYRUN=1` | 只探测/打印 |
| `Q4_RUNTIME_NUMA_STRICT=1` | 绑定或反查失败直接 raise（默认降级告警） |
| `Q4_THREADS_PER_WORKER=<n>` | 仅诊断：显式限制线程池；默认不设置（runJ 证伪 OMP=16 净收益） |

runK 实测（gfx936 双卡 TP2，BF16，MTP K=2，max_num_seqs=1，256 token ×3）：
66.24 / 65.50 / 67.05 tok/s，4/4 与 `bench_dist_07.json` 逐位一致；
TP0→Node0/CPU 0-15/membind 0x1，TP1→Node5/CPU 80-95/membind 0x20，
verify_ok=True。与 runI 官方绑核 67.13 同处波动带，判定等价并固化为默认基线。

已知残留：绑定发生在 python/torch import 之后，import 期约 1.3GB 匿名页可能
先落在其他 node（runK 抽查 TP0 匿名页约 49% 在 N0）。后续可把钩子再提前到
`worker_main` 入口，或绑后 `move_pages` 迁页；当前未做。

## q4_attn_fast.py（实验性，默认关闭，runL 未通过逐位门禁）

`Q4_ATTN_FAST=1` 才安装的 GDN metadata 单请求 spec-decode 快路径试验。
**runL clean 256 与冻结基线不一致（首个差异 token 3，接受长度 2.25→1.40），
不得作为性能基线；保留代码与 `Q4_ATTN_FAST_DBG` 字段对照开关用于后续修复。**
详见 `docs/host-opt/2026-12-18-runtime-numa-runK-attnfast-runL.md`。
