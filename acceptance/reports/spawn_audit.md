# A05 — Worker 初始化插桩与 spawn 子进程审计报告

> 专项边界：显式 bootstrap 注入插桩（`sitecustomize` 降级为兜底，可经 `Q4_DISABLE_SITECUSTOMIZE=1` 关闭）；
> spawn 子进程环境/加载顺序实测审计；六类故障场景 `deepest_stage` 定位；入口参数错误防回归。
> 所有证据来自远端集群 `/public/home/ac9nhstknb/q4main`（main 分支），审计原始数据存于
> `/public/home/ac9nhstknb/a05_audit/`。本报告只覆盖本专项路径，不涉及 `src/`、`runtime/`、`ops/` 产品代码。

## 0. 结论摘要与作业台账

| 项 | 值 | 档位 / 说明 |
|---|---|---|
| 仓库 / 分支 | `/public/home/ac9nhstknb/q4main` / `main` | 已实现 |
| 解释器 | `/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10`（CPython 3.10.22） | 裸节点实测 |
| vLLM 版本 | 0.32.0（`venv310`） | 裸节点实测 |
| 宿主 glibc | 2.28 | 裸节点实测 |
| DTK（生产 / 裸节点） | 26.04（`/public/software/compiler/dtk-26.04`） | 裸节点实测 |
| 验收作业 | **1397668** | 见下 |
| 首版失败作业 | 1397661（FAILED，4 cpu / 17 s / exit 1：批处理环境缺 `LD_LIBRARY_PATH`，`import torch` 先于 argparse 校验报错；已在 sbatch 内 `source activate_q4env.sh` 后由 1397668 取代） | 重试记录，不计入验收 |

### 1397668 台账（sacct 实测回读）

```
JobID     Partition  AllocCPUS  Elapsed  State      ExitCode
1397668   [REDACTED_CLUSTER]  4          00:01:04 COMPLETED  0:0
1397668.batch      4          00:01:04 COMPLETED  0:0
1397668.extern     4          00:01:04 COMPLETED  0:0
```

- 摘要文件 `acceptance/reports/a05-summary-1397668.txt`：`PASS=132 FAIL=0 ERROR=0 SKIP=1 TOTAL=133`，主机 `[REDACTED_NODE]06`，`gres=none`。
- 单条 skip 为真机 vLLM worker 模块在 CPU 节点不可导入的边界用例（类别匹配 `glibc_2.30`，携带原始 `ImportError: GLIBC_2.30 not found`），非真实回归。
- 作业约束：`--partition=[REDACTED_CLUSTER] --cpus-per-task=4 --mem=10G --gres=none --time=00:30:00`；未申请 GPU/DCU，未连接加速器端口，未加载正式权重。
- 排除项：`tests/test_a10_fault_replay.py` 为其他 agent 在途 WIP（跨文件顺序导致 2 处 `_FakeProc` 缺 `pid` 失败），sbatch 以 `--ignore` 排除，不计入本专项计数。

---

## 1. 六个 spawn 审计问题（裸节点实测）

证据原始文件（`/public/home/ac9nhstknb/a05_audit/`）：
`A_both.json`（双开：sitecustomize + 显式 audit_probe）、`B_nofallback.json`（`Q4_DISABLE_SITECUSTOMIZE=1`）、
`C_parent.json` / `C_child.json`（multiprocessing spawn 父子实测）、`traces/stages-*.jsonl`（各进程 NDJSON 启动记录）。

### Q1 — 解释器绝对路径与 `argv[0]`

- `sys.executable`（A / B / C 父子一致）：
  `/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10`。
- `argv0` 分阶段（NDJSON 实测，`traces/`）：
  - 解释器启动期（`-m` / spawn `-c` 引导）：`argv0` 为 `-m` 或 `-c`（sitecustomize 记录）。
  - 显式 bootstrap / audit_probe 模块被导入后：`argv0` 为脚本绝对路径，
    如 `/public/home/ac9nhstknb/q4main/acceptance/g0g9/probe_hooks/audit_probe.py`。
- spawn 链路：子进程先经 `-c` 引导重 exec（中间进程 pid 2873694，仅留 sitecustomize 记录，`argv0="-c"`），
  随后主模块作为 `__mp_main__` 重导入（子进程 pid 2873696：sitecustomize 记录 `argv0="-c"`，audit_probe 记录 `argv0=<脚本绝对路径>`）。
- 证据：`A_both.json::sys_executable/argv0`、`B_nofallback.json`、`C_parent.json`、`C_child.json`、
  `traces/stages-2873694.jsonl`、`traces/stages-2873696.jsonl`。

### Q2 — `PYTHONPATH` 组成与顺序

实测 `PYTHONPATH`（A/B/C 一致）：

```
/public/home/ac9nhstknb/q4main/acceptance/g0g9/probe_hooks
:/public/home/ac9nhstknb/q4main
:/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages
```

- 顺序来源（`stages/g8_model.py::probe_env`）：`probe_hooks` 第一（`bootstrap`/`sitecustomize` 可导入）→ 仓库根第二（`acceptance` 包可导入）→ venv site-packages 第三（vllm/torch）→ 继承的旧 `PYTHONPATH` 置末位。
- 证据：各 JSON 的 `PYTHONPATH` 字段；`test_probe_env_layout_puts_hooks_first` 通过。

### Q3 — `sys.path` 前 3 项及来源

实测 `sys_path_head`（A/B/C 一致）：

| 序号 | 路径 | 来源 |
|---|---|---|
| 0 | `/public/home/ac9nhstknb/q4main/acceptance` | 既有环境 / 启动器注入（`acceptance` 包根） |
| 1 | `/public/home/ac9nhstknb/q4main` | `PYTHONPATH`（repo） |
| 2 | `/public/home/ac9nhstknb/q4main/acceptance/g0g9/probe_hooks` | `PYTHONPATH`（hooks） |

- 完整 `sys.path` 另含 venv site-packages、q4py 标准库（`python310.zip`、`lib/python3.10`、`lib-dynload`、q4py site-packages）。
- 注意：`sys.path[0]` 为 `-m` 启动下的当前工作目录解析结果，与 `PYTHONPATH` 顺序不逐位对齐； hooks 位于第 3 位。
- 证据：各 JSON 的 `sys_path_head` / `sys_path_all`。

### Q4 — 完整启动参数（`argv`）

- 双开 / 兜底场景（A）：`[<audit_probe.py 绝对路径>, "dump"]`。
- spawn 父进程（C_parent）：`[<audit_probe.py 绝对路径>, "spawn_parent"]`。
- spawn 子进程（C_child）：dump 字段 `argv` 为 `[<audit_probe.py 绝对路径>, "spawn_parent"]`；NDJSON 启动期记录其经 `-c` 引导（`argv0="-c"`）。
- 证据：`A_both.json::argv`、`C_parent.json::argv`、`C_child.json::argv`、`traces/stages-2873696.jsonl`。

### Q5 — hook 加载顺序

实测加载链（启动期 → 显式期）：

1. **`site.py`**（解释器内置，隐式，不可关）。
2. **`.pth` 文件**：扫描到 2 个 `distutils-precedence.pth`（venv 与 q4py 各一），均仅含 setuptools `_distutils_hack` shim 行，**与本专项插桩无关**；未发现其他注入 import hook 的 `.pth`。
3. **`sitecustomize.py`**（兜底 hook）：有 `Q4_TRACE_DIR` 时 `bootstrap_install(source="sitecustomize")`；`Q4_DISABLE_SITECUSTOMIZE=1` 时直接返回（`sitecustomize_disabled=true`，不安装）。
4. **显式 install**：`bootstrap` / `audit_probe` 模块级 `bootstrap_install(source="bootstrap"|"audit_probe")`，在主模块重导入时执行。

NDJSON 顺序证据（`traces/stages-2873211.jsonl`）：首条 `source=sitecustomize`（启动期，`argv0="-m"`）→ 次条 `source=audit_probe`（显式，`argv0=<脚本绝对路径>`）。
`.pth` 扫描证据：各 JSON `pth_with_import` 字段。

### Q6 — spawn 重入会重复执行哪些初始化

实测（C_parent pid 2873548 → 中间引导 2873694 → 子进程 2873696）：

- **会重复**：解释器重新 exec；`site.py` / `.pth` / `sitecustomize` 重新执行；主模块作为 `__mp_main__` 重新导入；模块级 `bootstrap_install` 再次运行。
- **不会重复（幂等保证）**：插桩 finder 全局只安装一次（全局 `_finder`）；目标方法只包装一次（`_wrapped` 标记 / MARKER），重复 install 不产生重复 finder、不重复包装、不重复记录。
- 证据：`C_parent.json`、`C_child.json`、`traces/stages-2873694.jsonl`、`traces/stages-2873696.jsonl`；
  幂等性由 `test_both_routes_install_once_without_duplicate_records` 与 `test_explicit_bootstrap_markers_without_sitecustomize` 覆盖。

---

## 2. 两条路径的 stage 序列证据

### 2.1 替身路径（`acceptance/g0g9/sim/fake_worker.py`，**替身 dummy，只读未改**）

- marker 格式：CrashGuard 状态**快照 JSON**（非 NDJSON）；快照文件：`fake_normal.json`、`fake_exception.json`。
- **正常序列**（`fake_normal.json`，pid 2907675）：
  `WORKER_INIT` enter/exit → `MODEL_LOAD` enter/exit → `PROFILE_RUN` enter/exit，三阶段 `ok=true`。
- **异常序列**（`fake_exception.json`，pid 2907825）：
  `WORKER_INIT` enter/exit → `MODEL_LOAD` enter/exit → `PROFILE_RUN` enter → `PROFILE_RUN` fail，
  失败原因 `RuntimeError: simulated profile_run failure: out of memory`，快照 `failure` 字段与 traceback 落盘。

### 2.2 真实指向 vLLM 路径（standin 仿真；真机部分待真机验证）

- 真机 worker 模块在 CPU 节点不可导入（`No HIP GPUs` / `libgalaxyhip.so.5` / `GLIBC_2.30` 限制），故以 vLLM 0.32.0 同名同构 standin 仿真：`a05_audit/standin/vllm/v1/worker/gpu_worker.py`、`gpu_model_runner.py`。
- NDJSON 序列（`real_traces/stages-3019933.jsonl`，pid 3019933）：
  1. `__BOOTSTRAP__` install `sitecustomize`（`argv0="-m"`）
  2. `__BOOTSTRAP__` install `bootstrap`（`argv0=<bootstrap.py 绝对路径>`）
  3. `PROFILE_RUN` enter
  4. `PROFILE_RUN_BODY` enter
  5. `DUMMY_RUN` enter
  6. `DUMMY_RUN` fail —— `RuntimeError: gdn prefill kernel failed`（最内层失败帧，**deepest_stage = DUMMY_RUN**）
  7. `PROFILE_RUN_BODY` fail（同一异常向上传播）
  8. `PROFILE_RUN` fail（同一异常继续上抛）
- 目标包装表（`instrument.py::TARGETS`，共 **8** 个目标方法）：
  - `vllm.v1.worker.gpu_worker.Worker`：`init_device`(INIT_DEVICE)、`load_model`(LOAD_MODEL)、`determine_available_memory`(PROFILE_RUN)、`initialize_from_config`(INIT_KV_CACHE)、`compile_or_warm_up_model`(COMPILE_WARMUP)。
  - `vllm.v1.worker.gpu_model_runner.GPUModelRunner`：`profile_run`(PROFILE_RUN_BODY)、`_dummy_run`(DUMMY_RUN)、`capture_model`(CAPTURE_MODEL)。
- **待真机验证**：真机（gfx936 / 海光 DCU 双卡）上 vLLM `WorkerProc.worker_main` spawn 出的真实 Worker，其 8 个目标方法的包装与 stage 序列，CPU 节点无法导入验证，需在真机加速器节点补测。

---

## 3. 六类故障场景 `deepest_stage` 定位结论

用例文件：`acceptance/g0g9/checks/test_a05_scenarios.py`（19 例，1397668 全部 PASS）。

| # | 场景 | 用例 | 结论 | 档位 |
|---|---|---|---|---|
| 1 | 嵌套异常传播 | `test_scenario_nested_exception_propagation` | PASS：异常沿包装层逐层上抛，`deepest_stage` 定位到最内层失败帧 | CPU 已验证（真子进程）+ 仿真 |
| 2 | 多 Worker 并发 | `test_scenario_multi_workers_resolve_independently` | PASS：多个 Worker 各自独立解析 stage，互不串扰 | CPU 已验证 |
| 3 | SIGKILL | `test_scenario_sigkill_leaves_unfinished_trace` | PASS：被 SIGKILL 的 Worker 留下未完成 trace，无正常 exit | CPU 已验证 |
| 4 | SIGSEGV | `test_scenario_sigsegv_leaves_unfinished_trace` | PASS：段错误 Worker 留下未完成 trace，未被误判正常退出 | CPU 已验证 |
| 5 | 静默消失 / 超时被杀 | `test_scenario_silent_disappearance_after_timeout`、`test_scenario_die_during_is_unfinished` | PASS：超时/中途死亡的进程标记为未完成 | CPU 已验证 |
| 6 | 并发故障 | `test_scenario_concurrent_faults_pick_deeper_frame` | PASS：并发故障下各自取最深失败帧 | CPU 已验证 |

---

## 4. 显式路径 vs 兜底证明

| 验证点 | 用例 | 实测结论 | 证据 |
|---|---|---|---|
| 显式路径生效、关闭兜底仍出 marker | `test_explicit_bootstrap_markers_without_sitecustomize` | `Q4_DISABLE_SITECUSTOMIZE=1` 下 `installed_sources=["audit_probe"]`，`sitecustomize_disabled=true`，marker 完整 | `B_nofallback.json` |
| 双开无重复包装 / 无重复记录 | `test_both_routes_install_once_without_duplicate_records` | `installed_sources=["sitecustomize","audit_probe"]`；每个阶段 enter 一次，sources 不重复 | `A_both.json`、`traces/stages-2873211.jsonl` |
| 兜底无 trace 目录时惰性不安装 | `test_fallback_inert_without_trace_dir` | 无 `Q4_TRACE_DIR` 时 sitecustomize 不安装 hook | 用例断言 |

---

## 5. 入口参数错误防回归结论

用例文件：`acceptance/g0g9/checks/test_a05_scenarios.py`。

| 校验点 | 用例 | 结论 |
|---|---|---|
| 缺必需参数 `--rank` | `test_worker_probe_missing_required_arg_fails_readably` | 非零退出，argparse 报 `the following arguments are required: --rank`，消息可读 |
| `--rank` 非法值（`abc`） | `test_worker_probe_illegal_rank_value_fails_readably` | 非零退出，报非法整数值 |
| 缺 `--entry` | `test_bootstrap_requires_entry` | 非零退出，argparse 报缺 `--entry` |
| entry 路径不可用 | `test_bootstrap_bad_entry_fails_readably` | 非零退出，返回可读错误消息 |
| trace 目录不可写 | `test_ensure_trace_dir_reports_unwritable` | `ensure_trace_dir` 返回可读错误消息，不抛裸异常 |
| trace 目录可写 | `test_ensure_trace_dir_ok` | 通过 |
| argv 形状稳定 | `test_bootstrap_argv_shape_is_stable` | `bootstrap_argv` 为 keyword-only，历史位置参数吞参不会静默通过 |
| 空 traces 属性 | `test_attribute_empty_traces_is_not_a_crash` | 无 trace 时读取属性不崩溃 |

---

## 6. 容器对照（可选增强，**非** A05 验收前提）

> 容器仅作为额外一组对照证据；**不替换**裸机 CPU 回归，也不因此多投作业。

### 6.1 已知事实（来自他人作业 1397645，未重复提交同类容器探测）

- 现成镜像：`/public/software/VersionHub/af3/ai4s-af3_dtk25042.sif`（4.5 G）。
- 容器内：`Ubuntu 22.04.5 LTS`，glibc **2.35**；宿主仅 glibc 2.28。
- 计算节点**无 squashfuse**：每次 `apptainer exec <sif>` 都会全量解包 4.5 G 到临时沙箱，首条约 9 分钟；20 分钟的 1C 作业仅够跑一条 exec。
  - 禁止“多条命令各起一个 `apptainer exec`”的循环；如需批量检查，应 `apptainer build --sandbox` 只解一次，或在单个 sbatch 内一次解包跑完所有检查；sandbox 建议放节点本地 `/tmp` 再拷回产物（`/tmp` 不跨节点）。

### 6.2 容器内环境审计（本专项未取，列待验证，未编造）

| 审计项 | 容器内取值 | 状态 |
|---|---|---|
| `sys.executable` | 未取 | **待验证** |
| `PYTHONPATH` 组成/顺序 | 未取 | **待验证** |
| `sys.path` 前 3 项及来源 | 未取 | **待验证** |
| hook 加载顺序（site.py→.pth→sitecustomize→显式 install） | 未取 | **待验证** |
| 因 glibc 被 skip 的用例在容器内是否可真实运行 | 未取 | **待验证**（容器 glibc 2.35 不存在裸机 2.28 的 `GLIBC_2.30` 导入限制，理论上或可跑起来） |

### 6.3 两条硬警告（必须遵守）

- **(a) DTK 版本不等价**：该镜像为 **DTK 25.04.2**，生产 / 裸节点为 **DTK 26.04**。二者不得宣称等价；差异须逐项记录，容器对照结果不能直接外推到生产环境。
- **(b) 容器内禁用 `--nv` / 不开 GPU**：容器对照一律不挂加速器，不传 `--nv`，不申请 GPU/DCU；本专项容器对照不连接任何加速器端口、不加载正式权重。

---

## 7. 未解决项与档位

| 未解决项 | 档位 | 说明 |
|---|---|---|
| 真机 Worker（vLLM `WorkerProc.worker_main` 真实 spawn）8 个目标方法的包装与 stage 序列 | **待真机验证** | CPU 节点不可导入 vllm worker 模块；需在 gfx936 / 海光 DCU 双卡真机节点补测 |
| 容器内 Python 身份 / `PYTHONPATH` / `sys.path` / hook 顺序 | **待验证** | 本专项未另投容器作业；受 squashfuse 缺失与单次解包成本限制 |
| `tests/test_a10_fault_replay.py` 跨文件顺序失败（`_FakeProc` 缺 `pid`） | 其他 agent 在途 WIP，**不在本专项边界** | sbatch 已 `--ignore` 排除，未改动其文件 |

---

## 8. R1 处置：probe-wiring 导入错误类别断言恢复

- 文件：`acceptance/g0g9/checks/test_probe_wiring.py`（本专项归属路径）。
- 问题：提交 86d50d5 将原断言（只在“CPU 节点不可导入”这类预期原因下才 skip，校验错误类别与非空）弱化为“任何 `import_error` 存在即无条件 skip”，会吞掉语法错误、依赖损坏、模块改名、循环导入等真实回归，测试失去拦截力。
- 处置：
  1. 恢复**非空 + 类别**校验：新增 `_CPU_IMPORT_MARKERS` 白名单（`hip gpus` / `galaxyhip` / `rccl` / `amdhip` / `glibc_2.30` / `llguidance`）；错误消息非空且命中白名单才 skip，否则直接 `AssertionError` 不 skip。
  2. skip reason 携带**原始错误消息**，真机上可第一时间看清原因。
  3. 增补两个加强型 wiring 用例：显式 bootstrap 关兜底仍出 marker；双开每阶段 enter 一次、sources 不重复。改动方向为**加强**，未放松任何断言。
- 实测：1397668 中该文件 `10 passed, 1 skipped`；唯一 skip 为真机 worker 不可导入边界（类别 `glibc_2.30`，携带原始 `ImportError`），与 R1 修复后的预期一致。
