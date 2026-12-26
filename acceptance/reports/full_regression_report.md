# C01 全量回归 + C02 并发/压力/故障注入报告

- 专项：C01 全量回归、C02 并发/压力/故障注入、flaky 排查、孤儿进程审计
- 执行账号：__HPC_USER__　集群：[REDACTED_HOST]（[REDACTED_CLUSTER]，计算节点 [REDACTED_NODE]06）
- 日期：2026-12-10（CST）
- 作业：**Slurm Job 1397901**（`q4-c01-regress`，`--cpus-per-task=16 --mem=32G --gres=none`）
- 代码 HEAD：**caee2ad**（full `caee2ad8c8b1b6d9257031e8226cb2fa75157e32`）
- 节点环境：`glibc 2.28`，nproc 128（分配 16 核），无 DCU、无模型权重、不连 [REDACTED_PORT]
- 口径标注：**CPU 已验证**（本仓 CPU 单测/探针）／**仿真已验证**／**待真机**。全量回归通过 ≠ 真机通过。

> 边界：本报告不修改任何已有测试断言；发现的真实缺陷仅在第 5 节记录证据与整改建议。未触碰
> `acceptance/g0g9/checks/`、`acceptance/model/`、`acceptance/memory/`、`acceptance/checks_boltops/`、
> `acceptance/gpu_offline/`、`ops/`、`third_party/`。

## 1. 测试收集清单（全工程发现，不是只跑改过的模块）

枚举口径：`acceptance/**/test_*.py` + `runtime/tests/test_*.py`，共发现 **43** 个测试文件。
纳入 C01/C02 在范围 **30** 个；排除 **13** 个（他专项在制 / 遗留快照，见下表）。

### 1.1 在范围（30，已执行）

| 目录 | 文件 |
|---|---|
| `acceptance/g0g9/checks/` | test_a05_scenarios, test_a10_fault_replay, test_cleanup_safety, test_crash_guard, test_fake_enginecore, test_gpu_gate, test_instrument, test_probe_wiring, test_proc_identity, test_proc_registry, test_proc_supervisor, test_runtime_sim |
| `acceptance/ops_cpu/` | test_ops_cpu, test_tiny_model, test_triton_interpret |
| `acceptance/model/` | test_deform, test_layer_diff, test_structure_audit, test_tiny_consistency |
| `acceptance/memory/tests/` | test_budget |
| `acceptance/tests/` | test_base, test_fault_injection, test_native_refs, test_report, test_runner |
| `runtime/tests/` | test_controller, test_envcheck, test_hwcheck, test_proc, test_state |

### 1.2 排除（13，未纳入本次回归，附原因）

| 文件 | 排除原因 |
|---|---|
| `acceptance/checks_boltops/test_boltops_dispatch.py` | 另一 Agent 在制套件（C01 不属本专项） |
| `acceptance/checks_boltops/test_boltops_vendor.py` | 另一 Agent 在制套件 |
| `acceptance/checks_b12/test_engram.py` | 另一 Agent 在制套件（C01 不属本专项） |
| `acceptance/checks_b12/test_mtp.py` | 另一 Agent 在制套件 |
| `acceptance/checks_b12/test_ple.py` | 另一 Agent 在制套件 |
| `acceptance/tools/g_gate/tests/test_g_gate.py` | 另一 Agent 在制套件 |
| `acceptance/g0g9/tests_rootlegacy_0121/test_cleanup_safety.py` | 遗留快照（rotted）；其 sim runner 在 hang/SIGKILL worker 上挂起调度器（缺陷 D-legacy，见 5.2） |
| `acceptance/g0g9/tests_rootlegacy_0121/test_crash_guard.py` | 同上遗留快照 |
| `acceptance/g0g9/tests_rootlegacy_0121/test_fake_enginecore.py` | 同上遗留快照 |
| `acceptance/g0g9/tests_rootlegacy_0121/test_gpu_gate.py` | 同上遗留快照 |
| `acceptance/g0g9/tests_rootlegacy_0121/test_proc_guard.py` | 同上遗留快照（旧 API 签名/输出键不匹配，失败属遗留失效） |
| `acceptance/g0g9/tests_rootlegacy_0121/test_proc_registry.py` | 同上遗留快照 |
| `acceptance/g0g9/tests_rootlegacy_0121/test_proc_supervisor.py` | 同上遗留快照 |

## 2. C01 全量回归结果（精确计数）

### 2.1 汇总

| 跑次 | 收集 | PASS | FAIL | ERROR | SKIP | 耗时(壁钟) |
|---|---:|---:|---:|---:|---:|---:|
| 回归（regression，8 分片并行） | 270 | 269 | 0 | 0 | 1 | 38.2 s（最长分片） |
| 压力轮次 1 | 270 | 269 | 0 | 0 | 1 | 104.18 s |
| 压力轮次 2 | 270 | 269 | 0 | 0 | 1 | 96.90 s |
| 压力轮次 3 | 270 | 269 | 0 | 0 | 1 | 101.48 s |
| 压力轮次 4 | 270 | 269 | 0 | 0 | 1 | 111.35 s |
| 压力轮次 5 | 270 | 269 | 0 | 0 | 1 | 107.79 s |

- **合计权威证据：6 次跑次，每次 270 collected；269 passed / 0 failed / 0 error / 1 skipped。**
- 0 个失败、0 个错误；JUnit XML 中 `<failure>` / `<error>` 标签计数均为 **0**（`acceptance/checks_c01/regression/`、`rounds/round1..5/`）。
- 被跳过用例（1，环境守卫，非失败）：
  `acceptance/g0g9/checks/test_probe_wiring.py::test_real_vllm_still_cannot_be_imported_here`
  —— 该用例在真实 vllm 可导入时跳过，属预期环境分支。

### 2.2 回归分片明细（regression，8 分片并行）

| 分片 | 壁钟 s | rc |
|---|---:|---:|
| reg-s0 | 16.079 | 0 |
| reg-s1 | 11.987 | 0 |
| reg-s2 | 5.702 | 0 |
| reg-s3 | 1.526 | 0 |
| reg-s4 | 26.488 | 0 |
| reg-s5 | 2.208 | 0 |
| reg-s6 | 2.055 | 0 |
| reg-s7 | 38.154 | 0 |

### 2.3 失败项三分类

在范围套件本次回归 **无失败项**。历史/排除范围内的失败归属（不记作 active 产品缺陷）：

| 失败（来自排除目录） | 分类 | 定性 |
|---|---|---|
| `tests_rootlegacy_0121/test_proc_guard.py`（4 例） | 环境/遗留失效 | 遗留快照沿用旧 API 签名与输出键，与 active 代码不匹配；非当前产品缺陷，应随快照退役 |
| `tools/g_gate/tests/test_g_gate.py` | 他专项在制 | 另一 Agent 套件的 verdict/gates 断言，不属 C01 判定范围 |
| `tests_rootlegacy_0121/` 挂起用例 | 真实缺陷（遗留 harness） | 见 5.2 D-legacy：sim runner 不回收 hang worker，永久阻塞调度器 |

> 分类口径：**环境限制**（glibc/无卡/无权重，导致无法在 CPU 加载原生栈或上卡）、**真实缺陷**（代码/监督逻辑在争用或异常路径下行为不正确）、**测试写错**（断言/夹具本身有误）。本次在范围套件未出现"测试写错"类失败。

## 3. C02 并发 / 压力 / 故障注入

### 3.1 并发（两个不相交子集并行，验证无相互污染）

| 子集 | 结果 | 壁钟 s |
|---|---|---:|
| conc_a（前半） | 154 passed, 1 skipped | 66.976 |
| conc_b（后半） | 115 passed | 40.640 |

- 合计 269 passed / 1 skipped，与串行回归一致；无交叉污染、无重复计数。
- 并发结束后孤儿进程审计：**0**（见 3.4）。

### 3.2 压力（5 轮重复跑）

- 每轮 270 collected，269 passed / 0 failed / 0 error / 1 skipped；5 轮结果完全一致。
- 壁钟波动：96.90 ~ 111.35 s（均值约 104.3 s，极差 14.45 s）；波动来自分片间子进程调度与节点共享负载，未出现结果翻转。

### 3.3 Flaky 用例

- **权威 6 次跑次内：未检测到结果翻转的用例（flaky = 0）。** `run_summary.json` 的 `flaky` 字段为空。
- **争用敏感风险（需点名，详见第 5 节）**：以下两个 SEGV 用例在隔离单跑时 3/3 通过，但在整组争用/高负载下会被超时升级路径误判为 SIGKILL 超时：
  1. `acceptance/g0g9/checks/test_proc_supervisor.py::test_sigsegv_is_signalled_and_has_fault_output`（已知时序缺陷）
  2. `acceptance/g0g9/checks/test_fake_enginecore.py::test_segv_is_signal_not_cleanup`（本次在争用的登录节点整组跑中复现：`assert 9 == 11`，`signal_no=9` 期望 11，`test_fake_enginecore.py:66`）
  - 定性：**争用敏感的 flaky 风险 + supervisor 升级误判的产品侧鲁棒性缺口**（见 5.1）；不是测试断言写错。

### 3.4 故障注入与孤儿进程证据

注入 harness：`acceptance/checks_c01/inject_probe.py`（8 种模式 + 6 路并发注入，CPU 无卡）。

顺序注入分类结果（全部 `classification_ok=True`）：

| 模式 | exit_kind | signal_no | returncode | 说明 |
|---|---|---:|---:|---|
| normal | exited | — | 0 | 正常退出 |
| exception | python_error | — | 1 | RuntimeError 于 PROFILE_RUN |
| nonzero | nonzero | — | 3 | 非零退出 |
| sigterm | signalled | 15 | 143 | SIGTERM |
| sigkill | signalled | 9 | -9 | SIGKILL |
| sigsegv | signalled | 11 | -11 | SIGSEGV（最深失败点定位到 PROFILE_RUN） |
| hang | timeout | — | 143 | 超时升级终止 |
| die_during | nonzero | — | 7 | MODEL_LOAD 阶段退出 7 |

并发注入：6 路同时注入（sigsegv/sigkill/exception/sigterm/die_during/hang），全部定位到对应阶段与信号。

**孤儿进程实测证据**：

| 审计点 | 孤儿数 |
|---|---:|
| 作业开始前 `orphans_initial` | 0 |
| 并发注入后 `concurrent.orphan_count` | 0（`orphan_pids=[]`） |
| 作业结束 `orphans_final` | 0 |
| 注入总结 `orphan_count` | 0 |

审计方式：`ps -eo pid,cmd` / `/proc/<pid>/cmdline` 匹配 `fake_worker.py`、`worker_probe.py`、`fake_enginecore.py` 子进程；无残留 worker。

## 4. 16 核使用情况（CPU 利用率证据）

Slurm 回读（`sacct -j 1397901 --format=JobID,Partition,AllocCPUS,Elapsed,State,ExitCode,TotalCPU,MaxRSS`）：

| 字段 | 值 |
|---|---|
| State / ExitCode | COMPLETED / 0:0 |
| AllocCPUS | 16 |
| Elapsed | 00:05:04 |
| TotalCPU | 08:44.388（524.39 s） |
| MaxRSS | 902380 K |

`/usr/bin/time -v` 包裹驱动：User time 447.95 s + System time 76.34 s = 524.29 s；**Percent of CPU 172%**；Elapsed 303.34 s；Max RSS 741232 K。

- CPU 利用率 = TotalCPU / Elapsed ≈ 524.39 / 304 ≈ **172.5%**（约 1.72 核平均），与 `/usr/bin/time` 的 172% 吻合。
- 说明：本次为 CPU 测试回归，工作负载以"串行 pytest 子进程 + 监督/探针"为主，8 分片并行；单分片内测试为串行子进程，故多核并未被占满。**已不再是"申请多核只跑单核"**：并行度为 8 分片，CPU 累计时间 8m44s 大于墙钟 5m04s；但受限于测试串行性质，平均仅用到约 1.72 核。真实算力占用（GPU/DCU kernel launch、MoE/注意力算子）待真机验收。

## 5. 已知/复核缺陷（证据 + 整改建议，未改已有测试）

### 5.1 缺陷 D-segv：SEGV 子进程在争用下被超时升级误判为 SIGKILL 超时

**现象**：两个 SEGV 用例隔离单跑 3/3 通过；整组争用时子进程被升级到 SIGKILL，退出信息记为 `timeout / supervisor:timeout`，`returncode=-9`、`signal_no=9`，掩盖了原生 SIGSEGV（期望 `signal_no=11`）。

**复现证据**：
- 隔离单跑（登录节点，各 3 次）：`test_fake_enginecore.py::test_segv_is_signal_not_cleanup` 6.22/3.94/3.60 s 全过；`test_proc_supervisor.py::test_sigsegv_is_signalled_and_has_fault_output` 2.75/2.96/2.81 s 全过。
- 争用整组跑：`test_fake_enginecore.py::test_segv_is_signal_not_cleanup` 失败，`assert 9 == 11`（`test_fake_enginecore.py:66`）。
- 探针：本 Q4PY 构建中，子进程自我 SIGSEGV/SIGABRT 的致命拆除（fatal teardown）耗时 1.8–4 s；SIGKILL 为 0.021 s 瞬时。争用下该拆除被进一步拉长。

**根因分析（代码路径：`acceptance/g0g9/proc_supervisor.py`）**：
1. `wait()` 一旦到超时截止点，即 `SIGTERM` → 宽限 5 s → 仍存活则 `SIGKILL` 整组，并把 `exit_kind` 记为 `timeout`、`terminated_by=supervisor:timeout`；升级后**没有复核子进程是否早已自 fault**。
2. 子进程原生故障信号只从 `proc.returncode` 推导；若 SIGKILL 在竞态中胜出，`-11` 被 `-9` 覆盖。快照信号回退仅在 `not timed_out and rc >= 128` 时生效，超时分支被抑制。
3. 争用下致命拆除变慢，叠加兄弟 worker 取消路径的 `terminate_group(grace=2.0)`，SEGV 子进程在拆除完成前被终止。

**定性**：测试对单核争用敏感是触发面；**supervisor 超时升级在争用下误判 SIGSEGV 为超时/SIGKILL，是产品侧（测试 harness 监督器）的鲁棒性缺口**。真实生产监督器（`runtime/q4runtime/proc.py`）有同样的 SIGTERM→宽限→SIGKILL 升级链，需一并复核。

**整改建议（不在本专项实施，不改断言）**：
1. 终止后先读 `/proc/<pid>/stat` 或子进程 CrashGuard 快照，恢复子进程原生故障信号，再区分"子进程自身故障"与"真挂起被清理"。
2. 超时分支下也允许从快照回填 `exit_signal`；升级记录保留"fault raced cleanup"标记，不要直接覆盖为纯超时。
3. 故障场景的超时/宽限预算应留出致命拆除余量；探针先读子进程状态快照再升级。

### 5.2 缺陷 D-legacy：遗留 sim runner 不回收 hang worker，永久阻塞调度器

**现象**：遗留快照 `tests_rootlegacy_0121/` 复用 `g0g9/sim/fake_enginecore.py`（active 用 `g0g9/fakes/fake_enginecore.py`，两者不同）。sim 版用 `ThreadPoolExecutor` 且 `shutdown(wait=True)`，hang 子进程 `timeout=None`；取消逻辑永远到不了，hang worker 不被回收，future 的 `sp.wait()` 永久阻塞 → 测试挂死 → pytest 挂死。已复现 `cancel_all`（hang+exception）与 `timeout`（hang+normal）两场景。

**定性**：遗留 harness 真实缺陷；active 版 fakes 已带 `HARD_TIMEOUT=8.0` + 显式 `terminate_group`，通过。前一作业 1397874 即因此挂起被取消。

**整改建议**：遗留快照应整体退役（不在 active 路径被引用）；若需保留，sim runner 必须补齐超时与整组终止逻辑，与 active fakes 对齐。

## 6. 待真机项

1. 真机 gfx936 上 torch / vllm / triton 全链路导入与 HSA 初始化、设备枚举。
2. 权重分片口径（专家/词表/共享专家复制 vs 按维分片）、KV/GDN 递归态真实形状与常驻显存。
3. profile_run 首条 TP all-reduce 是否在 RCCL 层阻塞（结合 `HSA_FORCE_FINE_GRAIN_PCIE=1`）。
4. MoE/注意力 kernel scratch 工作区尺寸与峰值显存实测。
5. 监督器在真实 worker 崩溃/超时下的故障信号归属（D-segv 修复建议在真机复核）。
