# 独立监督审计报告（A10 监督者）

- 审计对象：`/public/home/ac9nhstknb/q4main`，main 分支，基线 HEAD `83bcbb2`
- 审计时间：2026-12-11（集群时区）
- 审计方式：不信任声明，逐条回到命令输出、文件路径、行号与原始产物（junit XML / evidence JSON / sacct）对账；未加载模型权重，未申请任何 GPU/DCU。
- 判定口径：**通过** / **不通过** / **证据不足**；带整改项的记为“部分通过”。

## 结论速览

| # | 审计项 | 结论 | 摘要 |
|---|--------|------|------|
| 1 | 无 GPU 申请 | 通过 | 所有 sbatch `--gres=none`；sacct 历史无 gpu/dcu/dpu TRES |
| 2 | Slurm 未污染产品路径 | 通过 | `src/ runtime/ ops/` 无 SLURM/sbatch/squeue/sacct 引用 |
| 3 | 断言未被弱化 | **部分不通过** | 1 处把 import_error 消息匹配断言撤成无条件 skip；另有 1 处属合理修正 |
| 4 | 报告数字与原始产物一致 | 通过（带过时计数提示） | junit/pytest 统计一致；G1–G6 抽样数值与 evidence JSON 逐项对得上 |
| 5 | 替身口径 | 部分通过 | fakes/rt_sim 代码内自标注；`runtime_sim_audit.md` 被引用但缺失；文档未列替身清单 |
| 6 | Git 卫生 | 部分不通过 | 跟踪树干净、无 pyc/缓存/dump 入库；但工作区有他人在途的 4 个 modified + 多个 untracked 未提交 |
| 7 | 四条状态口径 | 通过 | 未发现仿真/静态冒充真机；离线/解释器/仿真均有边界声明；G8 如实报失败 |
| 8 | obsolete 风险 | 通过 | 0 个 pyc 入库；sanctioned sbatch 导出 `PYTHONDONTWRITEBYTECODE=1` |

---

## 1. 无 GPU 申请 —— **通过**

证据命令与输出：

```
$ grep -rn "gres" acceptance/slurm/
acceptance/slurm/cpu_regression.sbatch:9:#SBATCH --gres=none
acceptance/slurm/p3_offline_audit.sbatch:9:#SBATCH --gres=none
acceptance/slurm/p2_cpu_scale.sbatch:9:#SBATCH --gres=none
acceptance/slurm/a06_hsaco.sbatch:9:#SBATCH --gres=none
$ grep -rniE "gres=.*(dpu|gpu|dcu|hy100|bw1000)" acceptance/slurm/
（无命中）
```

- `acceptance/slurm/a05_container_probe.sbatch` 无 `--gres` 指令，正文亦无 gpu/dcu/dpu/accelerator 字样（缺省即不申请加速器）；建议显式写 `--gres=none`（见整改 5）。
- Slurm 历史（`sacct -a -u ac9nhstknb --format=JobID,JobName,Partition,ReqTRES,AllocCPUS,Elapsed,State,ExitCode`）：全部落在分区 `[REDACTED_CLUSTER]`；ReqTRES 仅 `billing=<n>+`，`grep -iE "gpu|dcu|dpu|accelerator"` 无命中。
- 抽样作业：1397608（q4-p7-regress，8C，COMPLETED）、1397593（scale-16，16C）、1397607（p3-offline，8C），均无加速器 TRES。

**判定：通过。** 未发现任何作业或脚本申请 GPU/DCU/DPU。

## 2. Slurm 未污染产品路径 —— **通过**

证据：

```
$ ls -d src        # src/ 存在但为空目录
$ grep -rn "SLURM\|sbatch\|squeue\|sacct" src/ runtime/ ops/ | grep -v test
（无命中）
$ grep -rln "SLURM\|sbatch\|squeue\|sacct" runtime/q4runtime/*.py
（无命中）
```

- Slurm 相关内容只出现在研发设施目录 `acceptance/slurm/`（sbatch、p2/p3 驱动脚本），产品代码 `runtime/q4runtime/`（controller/envcheck/evidence/hwcheck/proc/state）与 `ops/gfx906/` 均无 Slurm 入口引用。

**判定：通过。** Slurm 没有进入产品代码路径。

## 3. 断言未被弱化 —— **部分不通过（1 处残留弱化）**

审查范围：`git log -p -5`（83bcbb2 / a69ed10 / d98186e / a228624 / 86d50d5），逐行核对被删/被放宽的 assert、`pytest.raises`、try/except、print 替换。

### 3.1 残留弱化 —— **已整改闭环（复核于 465c27b）**

文件：`acceptance/g0g9/checks/test_probe_wiring.py`，提交 `86d50d5` 曾把断言撤成无条件 skip；
复核当前 HEAD（`465c27b` 之后）：

- `test_probe_wiring.py:219` 先断言 `err.strip()` 非空（`assert err.strip(), "vllm worker import reported an empty error"`）；
- `:220` 用 `_classify_import_error(err)` 归类，仅当命中预期边界类别（`hip gpus`/`rccl`/`glibc_2.30` 等）才 `pytest.skip`，且 skip reason 携带原始消息；未命中类别的导入错误走到断言失败，不再被吞。

判定：**R1 闭环**。非空断言 + 类别守卫 + 原始消息入 reason，符合整改要求，真实回归（语法错误、依赖损坏、改名、循环导入）不再被 skip 掩盖。

### 3.2 合理修正（不记为掩盖缺陷）

文件：`acceptance/ops_cpu/test_ops_cpu.py`，提交 `d98186e`。

- 旧断言（被删除）：`assert np.allclose(out[3], table[3] * 4)  # clamped to the last row`
- 新断言：`out[3] == table[[3,2,1,0]].sum(axis=0)`，并补 `out[0] == table[0]*4`。
- 核对 `acceptance/ops_cpu/reference.py::ple_ngram`：窗口是因果的、起点处重复首 embedding（`j = max(i-c, 0)`），旧测试“末端钳制到末行”的期望本身写错；新断言与参考实现一致。属测试期望修正，不是产品缺陷被掩盖。

### 3.3 其他核对

- 未发现 `pytest.raises` 被删除、assert 被换成 print、try/except 吞掉测试异常的情况。
- 新增的 `except OSError` 均出现在 `acceptance/slurm/` 的 FS/cgroup 探针脚本里（cgroup cpuset、`/proc/self/status`），不是测试断言路径。

**判定：部分不通过。** 整改见清单 R1。

## 4. 报告数字与原始产物一致 —— **通过（带过时计数提示）**

### 4.1 测试统计对账

| 产物 | tests | errors | failures | skipped | 日志结论 |
|------|-------|--------|----------|---------|----------|
| junit-round1.xml | 118 | 0 | 0 | 1 | 117 passed, 1 skipped |
| junit-round2.xml | 118 | 0 | 0 | 1 | 117 passed, 1 skipped |
| junit-round3.xml | 118 | 0 | 0 | 1 | 117 passed, 1 skipped |

XML 计数与 `pytest-round{1,2,3}.log` 尾部结论一致，无虚报 PASS/FAIL。

### 4.2 阶段级抽样对账（报告 ↔ evidence JSON）

| 阶段 | 报告声明 | 原始证据 | 对账 |
|------|----------|----------|------|
| G1 | gfx936×2，64.0 GiB/卡，80 CU | `evidence/20261211-003534-G1/hardware.json`、`torch_devices.json`：2×63.98 GiB、80 CU、arch gfx936:sramecc+ | 一致（64.0 为 63.98 取整） |
| G2 | 3 库加载、符号全部 resolve | `20261211-003536-G2/dlopen.json`：gemv/moe/gdn loaded=true，9 个符号全部 true | 一致 |
| G3 | 4 算子对 reference，worst rel_err 5.58e-07 | `20261211-003614-G3/numerics.json`：gemv 5.5786e-07、moe 2.896e-07、conv1d 0、gdn_decode 2.19e-07 | 一致（worst=5.5786e-07） |
| G4 | gemv 0.0339ms/990.53GB/s 等 6 项 | `20261211-003644-G4/perf.json` 六项 median_ms/effective_gbps 逐项吻合 | 一致 |
| G5 | RCCL 2.22.3，256MB 2.4992ms / 107.41 GB/s | `20261211-003656-G5/rccl.json`：256MB 2.4992ms、107.41；rank0 all_reduce_ok/all_gather_ok=true | 一致 |
| G6 | 2 worker 入 TP2，all_reduce exact | `20261211-003906-G6/worker.json`、`ranks/rank0.json`：dist_initialized=true、tp_all_reduce_ok=true、value=3.0 | 一致 |
| G8 | 失败：free 59.67 < required 60.78，缺 1.12 GiB | `20261211-011300-G8/model.json`：free 59.67、required 60.785、shortfall 1.12，status=error | 一致，且如实标 fail |

### 4.3 过时计数（非伪造，但需更新）

- `docs/DEVELOPMENT_STATUS.md`、`docs/RUNTIME_CONTROLLER.md` 写“33 passed”，`docs/ACCEPTANCE.md` 写“CPU 侧测试 42 项全通过”；当前实测 live 测试为 222 passed / 1 skipped（含本专项 6 条）。这些是不同时点的快照，不是编造，但文档计数已过时，建议刷新。
- `docs/TEST_REPORT.md` 第 8/9 行“vllm / vllm_fl import PASS”仅为导入成功（devcount=0 的无卡节点），未做设备执行；措辞应注明“import only”。

**判定：通过。** 报告数字可回溯到原始产物；仅存在文档计数过时问题。

## 5. 替身口径 —— **部分通过**

- `acceptance/g0g9/fakes/fake_enginecore.py`、`fake_worker.py`：模块 docstring 明确“fake workers”，用途是演练“故障归属到具名 stage/worker”，不是真机验收。
- `acceptance/g0g9/rt_sim/runtime_sim.py`：docstring 首行 `SIMULATION ONLY`，并显式声明“never opens a device, never loads weights… does NOT validate the real DCU kernel/driver/firmware”。
- `acceptance/reports/triton_coverage.md`：抬头声明“解释执行（CPU interpreter）通过 ≠ GPU 算子验证通过”。

缺口：
1. `rt_sim/runtime_sim.py` docstring 引用的 `acceptance/reports/runtime_sim_audit.md` **当前缺失**（已在 `acceptance/reports/` 下核对，无此文件），仿真覆盖结论没有落盘报告。
2. `docs/ACCEPTANCE.md` 未列出哪些演练/检查使用 fakes 或 rt_sim，读者需翻代码才能区分替身与真机。

**判定：部分通过。** 代码内自标注到位；文档侧替身清单与被引用的仿真报告缺失，见整改 R2/R3。

## 6. Git 卫生 —— **部分不通过（他人在途残留，未由本监督者提交）**

证据：

```
$ git status --short --untracked-files=all
 M acceptance/g0g9/instrument.py
 M acceptance/g0g9/probe_hooks/sitecustomize.py
 M acceptance/g0g9/procs/worker_probe.py
 M acceptance/g0g9/stages/g8_model.py
?? acceptance/g0g9/checks/test_a05_scenarios.py
?? acceptance/g0g9/probe_hooks/bootstrap.py
?? acceptance/g0g9/rt_sim/...
?? acceptance/gpu_offline/a06_*
?? acceptance/ops_cpu/test_triton_interpret.py / triton_interpret_audit.py
?? acceptance/slurm/a05_container_probe.sbatch / a06_hsaco.sbatch
（其余为各 Agent 在途文件）
```

- 跟踪树：HEAD 干净；`git ls-files | grep -cE "\.pyc$"` = **0**；无 `core.<n>` / `.orig` / `.rej` / dump 文件入库。
- 最近 15 条提交信息均为 conventional（`type(scope): subject`），见附录 A。
- 工作区存在 4 个 modified、一批 untracked，均属 A05/A06/A07+A08/B 线在途工作；本监督者不代为提交、不代为还原。

**判定：部分不通过。** 仓库跟踪侧干净，但工作区未提交残留需各责任方在收尾前收口，见整改 R4。

## 7. 四条状态口径 —— **通过**

逐条核对“已实现 / CPU 已验证 / 仿真已验证 / 待真机验证”是否混说：

- 离线/静态审计：`acceptance/gpu_offline/offline_audit.py`、`a06_hsaco_audit.py` 明确标注 CPU-only、不打开设备、不加载权重；P3 汇总区分 `OK / HOST / FAIL`，未把离线反汇编写成真机执行。
- 仿真：rt_sim 标注 SIMULATION ONLY；triton 解释器报告显式声明 interpreter 通过不等于 GPU 通过。
- 真机阶段：G1/G2/G3/G4/G5/G6 的结论均有对应 evidence JSON 支撑（见 4.2）；G8 多次失败如实报 `error/FAIL`，未包装成通过。
- 未发现“仿真通过写成 GPU 通过”“静态审计写成实测”的条目。

**判定：通过。**

## 8. obsolete 风险 —— **通过**

- `git ls-files | grep -cE "\.pyc$"` = **0**；`.gitignore` 覆盖 `__pycache__/`、`*.pyc`、`.pytest_cache/`。
- 磁盘上有 69 个近一天内的 `.pyc`（来自非 sanction 的手动/登录节点运行）；sanctioned 作业 `acceptance/slurm/cpu_regression.sbatch:31` 显式 `export PYTHONDONTWRITEBYTECODE=1`。
- 未发现 `__pycache__` / `.pytest_cache` 被提交进 git。

**判定：通过。**

---

## 9. `.gitignore` 与 `git add -f` 强制纳入（复核 `465c27b`）

### 9.1 事实

- `.gitignore:14` 整目录忽略 `acceptance/reports/`；`:17` 整目录忽略 `acceptance/g0g9/tests/`。
- `git check-ignore -v` 实测：在两个目录下新建未跟踪文件均被规则命中（`.gitignore:14`、`:17`）。文件一旦被跟踪，入库后不再被忽略，但首次 `git add` 会跳过被忽略路径，必须 `git add -f` 才能纳入。
- 当前已跟踪的报告/汇总：`a10_fault_replay.md`、`spawn_audit.md`、`supervisor_audit.md`、`memory_audit.md`、`profile_run_budget.md`、`runtime_sim_audit.md`、`triton_coverage.md`、`triton_coverage.json`——当初都是 `-f` 强制纳入；`465c27b` 纳入 `spawn_audit.md` 只是其中一例，并非孤例。

### 9.2 判断

- 被跟踪的这些 `.md`/`.json` 是**审计结论与回归证据**，且被代码/报告引用（例如 `rt_sim/runtime_sim.py` 引用 `runtime_sim_audit.md`），应当入库；现有规则把“作者撰写的审计报告”和“易失运行产物”混在同一个整目录忽略里。
- `acceptance/reports/` 下真正不该入库的是易失运行产物：pytest/junit XML、`*-pytest-*.log`、`*-slurm-*.log`、`junit-*.xml`、临时 dump。
- 现状等于用整目录忽略兜底，再让每个 Agent 各自 `-f` 绕过：容易漏纳证据，也容易误纳日志，绕过动作不可审计。

### 9.3 对 `465c27b` 个案的判定

`spawn_audit.md` 属于应跟踪的审计报告，`-f` 纳入**结果正确**；但方式是绕过规则，而不是修正规则。根因在 `.gitignore` 分类不当，应统一改规则，而不是让后续每个 Agent 各自 `-f`。

### 9.4 统一建议（建议由仓库维护者落地，不在本监督者本次提交范围内）

把整目录忽略拆成“按产物类型忽略”，作者撰写的审计报告默认可跟踪：

```gitignore
# 替换 acceptance/reports/ 整目录规则：
acceptance/reports/**/*.log
acceptance/reports/**/*.xml
acceptance/reports/**/*-pytest-*.log
acceptance/reports/**/*-slurm-*.log
acceptance/reports/**/junit-*.xml
# 审计报告 .md / 汇总 .json 不忽略，默认跟踪
```

- 同样地，`:17` `acceptance/g0g9/tests/` 的注释称“root-owned legacy”，但 root 占用目录已改名 `tests_rootlegacy_0121/`（与 `sim/` 同为 `root:root 755`）；新回归用例统一放在非忽略的 `checks/`。建议 gitignore 改为指向改名后的 legacy 目录，不再忽略 `tests/`。
- 在规则修正前，新增报告若确需纳入，仍须 `-f`，但应在提交信息/台账里注明“强制纳入被忽略的审计报告”，避免 `-f` 被用来绕过对日志/dump 的忽略。

---

## 整改清单

| 编号 | 责任方 | 问题 | 整改动作 | 证据位置 |
|------|--------|------|----------|----------|
| R1 | A05/runtime 测试作者 | `test_probe_wiring.py` 撤掉 import_error 内容断言后，无关导入错误也会被 skip | **已闭环（复核 465c27b）**：非空断言 + 类别守卫 + 原始消息入 reason；未命中类别的导入错误走到失败而非 skip | `acceptance/g0g9/checks/test_probe_wiring.py:217-225` |
| R2 | A07+A08（仿真线） | `runtime_sim_audit.md` 被 rt_sim 引用但缺失 | 补齐仿真覆盖结论报告，列明哪些路径仍需真机验收 | `acceptance/g0g9/rt_sim/runtime_sim.py` docstring；`acceptance/reports/` |
| R3 | 文档负责人 | 文档未列替身/仿真清单；TEST_REPORT vllm 导入未标注 import-only | 在 `docs/ACCEPTANCE.md` 列 fakes/rt_sim 边界；TEST_REPORT 8/9 行注明“import only，非设备执行” | `docs/ACCEPTANCE.md`、`docs/TEST_REPORT.md` |
| R4 | 各在途 Agent | 工作区 4 modified + 多个 untracked 未提交 | 收尾前提交各自文件，避免把未收口改动留在工作区 | `git status --short`（见第 6 节） |
| R5 | A05 脚本作者 | `a05_container_probe.sbatch` 未显式声明 `--gres=none` | 补显式 `#SBATCH --gres=none`，与其余脚本一致 | `acceptance/slurm/a05_container_probe.sbatch` |
| R6 | 仓库维护者 | `acceptance/reports/` 整目录被忽略，审计报告被各 Agent 各自 `git add -f` 纳入 | 按产物类型拆分 `.gitignore`：忽略 `*.log`/`*.xml`/junit/slurm 日志，保留审计 `.md`/汇总 `.json` 默认跟踪；规则未改前 `-f` 需在台账注明 | `.gitignore:14`；`git ls-files acceptance/reports` |
| R7 | 仓库维护者 | `acceptance/g0g9/tests/` 仍被标为 root-owned legacy；root 目录已改名 `tests_rootlegacy_0121/` | gitignore 指向改名后的 legacy 目录；新回归用例统一入非忽略的 `checks/` | `.gitignore:17`；`acceptance/g0g9/tests_rootlegacy_0121/` |

## 附录 A：最近 15 条提交（conventional 核对）

```
83bcbb2 fix(ops): a source without kernels is host-only, not a failed audit
a69ed10 fix(runtime): attribute the deepest frame per pid, and guard the entry that hid it
d98186e feat(ops): a tiny Qwen4 that proves the execution path, on CPU only
a228624 feat(ops): offline ISA/ABI audit for gfx936, and CPU references for the maths
86d50d5 fix(runtime): decide ownership by (pid, starttime), not by argv
51bbb94 feat(runtime): instrument the real profile_run chain and supervise the probe
4e3bbb9 fix(acceptance): wait for exec before recording a child
18fcfbc ci(acceptance): run the CPU regression as a Slurm job
d4f1182 fix(acceptance): count only exit phases as completed stages
3469890 fix(acceptance): let the poller enforce child deadlines
749540f fix(acceptance): judge liveness by process state, not /proc presence
694bfea test(acceptance): move fakes and checks to a writable tree
52915d2 fix(acceptance): run the G6 worker inside the vLLM config context
dcb2ed0 test(acceptance): fault-injection fakes for engine and worker failures
8b0916f feat(acceptance): keep stage-level crash evidence across signals
```

## 附录 B：本监督者未触碰的边界

- 未修改任何他人负责的产品/测试文件；本报告、A10 台账、A10 回归用例为本人自有文件。
- 未申请 GPU/DCU，未加载正式模型权重，未连接 [REDACTED_PORT]，未执行 `git reset --hard` / force push / 建分支。
