# A07 GPU Runtime 行为仿真审计报告

> **仿真边界（先读）**：本报告全部结论来自 CPU 侧仿真
> （`acceptance/g0g9/rt_sim/runtime_sim.py`，用例 `acceptance/g0g9/checks/test_runtime_sim.py`）。
> 仿真不打开任何真机设备、不加载模型权重、不连接 [REDACTED_PORT] 容器。**仿真通过 ≠ 真机通过**；
> 下列各项只验证失败路径的“形状”与错误语义，真机 DCU 上的分配器、stream/event、
> 设备丢失与恢复行为仍属待真机项（见文末）。

## 1. 逐项结论

| # | 仿真领域 | 结论 | 对应用例（`test_runtime_sim.py`） |
|---|----------|------|----------------------------------|
| 1 | 显存分配器 | **仿真已验证**：单卡 63.98 GiB、vLLM `gpu_memory_utilization=0.95` 门槛；块级分配/释放可回收；碎片以“最大空闲块 vs 总空闲”统计；超门槛分配显式 OOM 报错，不静默成功。 | `test_card_capacity_and_utilization_gate`、`test_allocate_and_free_recovers_space`、`test_fragmentation_reports_largest_block_vs_total_free`、`test_ooms_raise_explicitly_instead_of_silently_succeeding`、`test_allocator_rejects_non_positive_size` |
| 2 | Stream 顺序 | **仿真已验证**：同 stream 按 FIFO 顺序合法；跨 stream 经事件同步后依赖合法。 | `test_same_stream_fifo_order_is_valid`、`test_cross_stream_with_event_synchronisation_passes` |
| 3 | Event 同步 | **仿真已验证**：跨 stream 数据依赖缺事件 → 判违例；wait 未 record 的事件 → 判违例；事件重复 record → 判违例。 | `test_cross_stream_data_dep_without_event_fails`、`test_wait_on_unrecorded_event_fails`、`test_event_double_record_is_rejected` |
| 4 | OOM 注入（0.95 门槛边缘） | **仿真已验证**：门槛边缘注入分配失败后，上层必须**明确报错**；不得悄悄降低利用率、不得悄悄切到低性能/部分结果路径。 | `test_injected_oom_at_threshold_is_surfaced_explicitly`、`test_oom_does_not_silently_fall_back_to_lower_perf_path` |
| 5 | 设备丢失 / 上下文失效 | **仿真已验证**：设备丢失后分配与 stream 提交均抛可定位错误（设备号、原因、最后操作号）；仿真对象不持有真机句柄。 | `test_device_lost_blocks_both_allocation_and_stream_ops`、`test_device_lost_error_is_locatable`、`test_simulator_opens_no_real_device` |

### 1.1 显存分配器细节

- 卡容量：`63.98 GiB`；可用额度 = `total × 0.95`，其余留给驱动/框架/碎片余量。
- 分配按 256 B 对齐，首次适配（first-fit）拆分块；释放后与相邻空闲块合并。
- 碎片率 `1 − 最大空闲块 / 总空闲`：空闲被拆碎时，即使总空闲充足，也给不出一块连续大张量。
- OOM 错误携带 `requested / largest_free_block / free_total / utilization_gate / region`，
  与真实 runtime“分配失败中止请求”的语义对齐；仿真不提供静默缩减工作集的后门。

### 1.2 Stream / Event 同步规则

- 同 stream：FIFO，写后读无需事件。
- 跨 stream：生产者写缓冲后必须 `record(event)`，消费者 stream `wait(event)`，之后读才合法；
  缺事件的跨 stream 读判为同步违例。
- 事件未 record 即 wait、同一事件被两个 stream 重复 record，均判违例。

### 1.3 OOM 降级路径（硬性验收条件）

门槛边缘注入失败时，仿真用例断言：错误向上抛出、已分配额度仍如实记账，
**上层不得返回部分/降配结果，不得悄悄下调利用率或切换低性能路径**。

### 1.4 设备丢失

`lose_device(reason)` 后置丢失态；此后任何分配/stream 操作抛 `SimDeviceLostError`，
错误携带设备号、原因、最后操作号，供上层定位。仿真内不存在真机句柄。

## 2. 容器对照（A08 第二轮，DTK 25.04.2 sandbox）

- **对照状态：已在容器内跑一轮解释执行探针**（作业 **1397822**，CPU-only，`--gres=none`，
  未用 `--nv`）。sandbox 在节点本地 `/tmp` 只解包一次，解包实测 **18 s**；之后对 sandbox 目录
  反复 exec，未循环重解 `.sif`。
- **环境阻塞已在库层面解开**：容器内 glibc **2.35**、libstdc++ **6.0.30**（含
  `GLIBCXX_3.4.30`）；以 Q4PY CPython 3.10.22 运行，**triton 3.6.0 可导入**、torch 2.10.0、
  numpy 1.26.4。裸机对照：glibc 2.28 无法加载 `libtriton.so`（缺 GLIBC_2.29）。
- **interpreter 仍未跑通**：合成 add 内核自检报 `InterpreterError: TypeError: cannot add
  pointers together`，本 fork 的 interpreter 张量运算路径存在缺陷；37 个生产内核
  `interpret-ok = 0`，明细见 `triton_coverage.md`。容器内 triton 可导入 ≠ interpreter 可执行。
- **硬警告 (a) 版本差异**：现成镜像为 **DTK 25.04.2**，生产环境为 **DTK 26.04**；
  两者用户态软件栈差异未逐项核对，**不得宣称镜像与生产等价**。
- **硬警告 (b) 禁开 GPU**：容器内一律禁用 `--nv`，不申请、不打开 GPU/DCU。
  容器只解决用户态软件栈，**解决不了 GPU 驱动 / kernel 侧差异**；
  因此“容器内仿真 / 导入通过”仍然 ≠ 真机通过。

## 3. pytest 计数（本专项作业实测）

> 数字由作业 `a07-<jobid>.log` / `a07-<jobid>-junit.xml` / `a07-<jobid>-counts.json` 回读填入。

- 作业 ID：**1397658**（见文末“Job ID 台账”）。
- 用例合计：**PASS 43 / FAIL 0 / SKIP 1**（total 44）。
- 本专项新增用例：A07 仿真 15 个（全部 PASS）；A08 包装 3 个（2 PASS、1 SKIP，环境阻塞）。
  仓库既有 `acceptance/ops_cpu` 26 个 CPU Reference 用例随作业一并回归（全部 PASS）。

## 4. 待真机 / 待补环境项

1. **真实 DCU 分配器**：块级分配/释放、碎片、OOM 阈值与 vLLM 实际 `gpu_memory_utilization`、
   KV cache 预留的交互，需在真机复核。
2. **真实 stream/event 语义**：HIP/RCCL 同步顺序、跨 stream 依赖、设备 reset / hang 后的
   识别与恢复路径，需真机压测。
3. **设备丢失可定位性**：真实驱动上报的错误码、复位状态与上层归因链路需真机核对。
4. **Triton 内核真机数值与性能**：见 `triton_coverage.md`；split-K 合并、KV/状态 cache
   语义必须在真机端到端验证。
5. **DTK 版本核对**：镜像 DTK 25.04.2 与生产 26.04 的用户态差异需逐项比对后再下等价结论。
6. **Triton interpreter 环境**：裸机 glibc 2.28 无法加载 bundled `libtriton.so`（缺 GLIBC_2.29）；
   容器内 glibc 2.35 已能导入 triton 3.6.0，但本 fork interpreter 张量运算路径报
   `cannot add pointers together`，尚不能解释执行生产内核。需换用 interpreter 完整的 triton
   版本或修复该路径后，再补逐内核解释执行与 Reference 比对。

## 5. Job ID 台账

| 作业 | 分区 | 核数 / 内存 | 状态 | ExitCode | 说明 |
|------|------|-------------|------|----------|------|
| 1397658 | [REDACTED_CLUSTER] | 4 / 16G | COMPLETED | 0:0 | A07 仿真 + A08 覆盖审计，CPU-only（`--gres=none`） |
| 1397822 | [REDACTED_CLUSTER] | 8 / 24G | COMPLETED | 0:0 | A08 第二轮：容器内 triton 导入探针 + interpreter 覆盖审计，CPU-only（`--gres=none`，无 `--nv`） |
