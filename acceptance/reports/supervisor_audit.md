# 独立监督审计报告（A10 监督者）

- 审计对象：`/hpc/home/__HPC_USER__/q4main`，main 分支，基线 HEAD `83bcbb2`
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
- Slurm 历史（`sacct -a -u __HPC_USER__ --format=JobID,JobName,Partition,ReqTRES,AllocCPUS,Elapsed,State,ExitCode`）：全部落在分区 `[REDACTED_CLUSTER]`；ReqTRES 仅 `billing=<n>+`，`grep -iE "gpu|dcu|dpu|accelerator"` 无命中。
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

## 10. 提交污染核查（`3a38984` / `ee2f94c`）

> 背景：多个 Agent 共用同一 git index / 工作区，`git add` 发生竞争。本节回到 `git show --stat`、`git ls-tree`、`py_compile`、实测回归逐项核对，不做 `reset` / `rebase` / 历史改写。核查时点 HEAD `ec90645`。

### 10.1 两个提交的入库清单

`3a38984`（`feat(ple): gated grouped-norm + dilated depthwise short conv (12 tests pass)`，parent `63dc8fe`，2026-12-11 05:39:41 +0800）共 **18 文件、+2480 行**。按归属专项拆三组：

| # | 文件 | 归属专项 | 说明 |
|---|------|----------|------|
| 1 | `acceptance/checks_b12/audit_b12.json` | **PLE / b12 线（非工具化专项）** | PLE 离线审计结果 |
| 2 | `acceptance/checks_b12/bench_shapes.json` | **PLE / b12 线** | decode/prefill 形状台账 |
| 3 | `acceptance/checks_b12/compile_audit_b12.py` | **PLE / b12 线** | 离线编译/指令统计脚本 |
| 4 | `acceptance/checks_b12/test_ple.py` | **PLE / b12 线** | PLE 回归用例（12 条） |
| 5 | `ops/gfx906/src/ple/ple_shortconv.hip` | **PLE / b12 线** | 门控归一 + 空洞短卷积内核 |
| 6 | `acceptance/checks_tooling/README.md` | g_gate 工具化专项 | 工具说明 |
| 7 | `acceptance/checks_tooling/g_gate.sbatch` | g_gate 工具化专项 | 门禁作业脚本 |
| 8 | `acceptance/tools/__init__.py` | g_gate 工具化专项 | 包标记 |
| 9 | `acceptance/tools/g_gate/__init__.py` | g_gate 工具化专项 | 包标记 |
| 10 | `acceptance/tools/g_gate/g_gate.py`（510 行） | g_gate 工具化专项 | 门禁编排主程序 |
| 11 | `acceptance/tools/g_gate/perf_collector.py`（346 行） | g_gate 工具化专项 | 性能采集器 |
| 12 | `acceptance/tools/g_gate/run_g_gate.sh` | g_gate 工具化专项 | 门禁入口脚本 |
| 13 | `acceptance/tools/g_gate/run_perf.sh` | g_gate 工具化专项 | 性能入口脚本 |
| 14 | `acceptance/tools/g_gate/supp_stages.py` | g_gate 工具化专项 | 补充阶段映射 |
| 15 | `acceptance/tools/g_gate/tests/__init__.py` | g_gate 工具化专项 | 包标记 |
| 16 | `acceptance/tools/g_gate/tests/test_g_gate.py` | g_gate 工具化专项 | 工具回归（15 条） |
| 17 | `acceptance/reports/gem5_mgpusim_assessment.md` | **跨线 acceptance 文档（A09/A11）** | 模拟器适用性评估 |
| 18 | `acceptance/reports/real_machine_runbook.md` | **跨线 acceptance 文档（C08/准入）** | 真机准入手册 |

`ee2f94c`（`chore(acceptance): set executable bit on g_gate entry scripts`，parent `3a38984`）仅改 `run_g_gate.sh`、`run_perf.sh` 两个文件的权限位，**0 插入 0 删除，无外线路径**，无污染。

**点名**：commit 消息是 `feat(ple)`，但入库内容同时混入了 g_gate 工具化专项的 11 个文件（#6–#16）和两份跨线 acceptance 文档（#17、#18）；反过来，从工具化专项视角，#1–#5 是被 index 竞争扫入的 PLE/b12 改动。

### 10.2 被误纳文件完整性逐个核验（HEAD `ec90645` 实测）

| 文件 | 完整性核验 | 结论 |
|------|-----------|------|
| `test_ple.py` / `compile_audit_b12.py` | `py_compile` 通过（COMPILE_OK）；两份 JSON `json.load` 解析通过 | 完整，非半截 |
| `audit_b12.json` / `bench_shapes.json` | 解析通过；`bench_shapes.json` 明示 Pending real-DCU benchmark，形状仅记录、CPU/离线不开设备 | 完整 |
| `ple_shortconv.hip` | 2 个 `__global__`（`ple_gate_kernel:20`、`ple_conv_dw_kernel:94`）；花括号 9/9 平衡；无 host launcher。与仓内 `engram_gather.hip`（86 行 7/7）、`mtp_verify.hip`（47 行 3/3）同一约定——只定义内核，launcher 在 Python/离线探针侧 | 完整，非截断文件 |
| 交叉引用 | `test_ple.py:21` `from acceptance.checks_b12 import reference_b12 as R`；`git ls-tree 3a38984` 证实 `reference_b12.py`/`conftest.py`/`__init__.py`/`test_engram.py`/`test_mtp.py`/`engram_gather.hip`/`mtp_verify.hip` 已在该 commit 树内（祖先链 `9dde6be`→`63dc8fe`→`3a38984`） | 无悬空 import |

后续实测回归：

- `acceptance/checks_b12` 全套 **40 passed in 0.74s**（13 engram + 15 mtp + 12 ple）。
- `acceptance/tools/g_gate/tests` **15 passed in 0.63s**。

后续历史：`git log --follow` 显示上述 7 个被扫文件在 `3a38984` 之后**均无再次提交**（仅该 commit 一条），PLE 专项没有基于半成品二次改写，也未与后续提交产生合并冲突。

### 10.3 结论与补救判断

- **不需要数据层补救**：HEAD 上无截断、无悬空引用、无语法损坏、无合并冲突，被扫入文件可编译、可解析、可跑绿。这是**归属/溯源问题**（三线改动并进同一 commit），不是坏代码。
- **不改写历史**：不做 `reset` / `rebase` / force push。建议：由 PLE/b12 专项与工具化专项各自核对自有文件终态与 commit 信息归属；如需要，可在后续补一条**说明性 commit** 记录本次归属拆分，不修改 `3a38984` 本身。
- 风险敞口：当前未观察到 PLE Agent 基于半成品继续改造成不一致（后续无二次触碰），但应在收尾前由 PLE 专项确认其算子终态与 `test_ple.py` 期望一致。

### 10.4 流程整改（可直接落地）

1. **提交路径精确化（首选）**：用 `git commit --only -- <本人路径...>`（或 `git commit <files>`）只提交显式列出的文件；**禁止** `git add -A` / `git add .` / 整目录 `git add acceptance/`。提交前必须 `git diff --cached --name-only` 核对清单，确认无他人文件再落盘。
2. **隔离 worktree**：多 Agent 并行时各自 `git worktree add <dir> <branch>`，独立 index 与工作区，从根上消除共享 index 竞争。
3. **串行化提交**：同一仓库同一时刻只允许一个 Agent 执行 stage + commit；其余 Agent 在工作区修改、排队提交，避免两个进程同时刷新同一 index。
4. **归属一致性**：commit 的 `type(scope)` 必须覆盖其全部入库文件；混入外线路径时在台账/提交信息里注明，便于后续溯源。

---

## 11. A / B / C 节点逐项验收记分卡

> 判定三档：**已达成**（有可回溯证据支撑该节点核心交付在 CPU / 仿真 / 离线层闭环；真机项有真机证据）／**部分达成**（代码/脚本/骨架落库，CPU 或离线部分通过，但数值、性能、真机或生产接线等关键子项未闭环）／**未达成**（无对应交付物，或仅有规划文字）。**不以测试通过数量代替节点结论。**
>
> 编号错位提示：仓库报告自编号与本简报编号存在错位（仓库把 `runtime_sim` 标 A07、triton interpreter 标 A08；简报口径 A07=HSACO 离线编译反汇编、A08=Runtime 行为仿真）。下表按**实质证据**映射，并在备注注明。

### 11.1 第一阶段 A

| 节点 | 判定 | 证据（commit / 报告 / Job ID / 关键数字） | 缺口 |
|------|------|--------------------------------------------|------|
| A01 四账号历史成果审计 | **未达成** | `reports/slurm_account_audit.md` 仅审计本账号 `__HPC_USER__`（单 assoc、未绑定 Account）；`grep` 仓库/docs 未见其他账号历史作业或成果材料 | 无第二/第三/第四账号的 sacct/成果对照材料 |
| A02 Slurm CPU 资源验证（多核是否真用多核） | **部分达成** | `slurm_account_audit.md`；Job `1397608` 8C/16G，AllocCPUS=8、TotalCPU 23.6s；32C 申请被 `AssocGrpCpuLimit` 硬拒（上限 16） | 无 cgroup cpuset / affinity / 每核利用率直证；“不是绑核失败”为推断，非直证 |
| A03 CrashGuard / ProcSupervisor / model_probe / g8_model 接线 | **部分达成** | `g0g9/crash_guard.py`、`proc_supervisor.py`、`procs/model_probe.py`、`stages/g8_model.py`；`test_crash_guard.py`、`test_proc_supervisor.py` 在回归内 | 真机 worker / 模型链未闭环；接线在 CPU 故障注入层验证 |
| A04 determine_available_memory / profile_run 插桩 | **部分达成** | `g0g9/instrument.py` + `checks/test_instrument.py`；profile_run 链插桩与探针监督落库 | 真机插桩读数 / 内存决策待上卡验证 |
| A05 Worker 初始化插桩 + spawn 审计 + 六场景 + 入口参数防回归 | **已达成（CPU/故障注入层）** | `reports/spawn_audit.md`；Job `1397668` `132 passed, 1 skipped in 62.83s`；`checks/test_a05_scenarios.py` | 结论限定 CPU/故障注入；真机 Worker 独立初始化未闭环 |
| A06 HIP/LLVM/HSACO/ABI/依赖/算子注册审计 | **已达成（离线静态）** | `reports/isa_audit.md`、`matrix_core_finding.md`；Job `1397824` 8C/24G/40s；25 源、110 内核、72500 指令；生产 `libq4moe.so` 9 内核/2874 指令，v_mmac/v_mfma=0 | 离线静态结论；吞吐/占用/数值待真机 |
| A07 全量 HSACO 离线编译与反汇编 | **部分达成** | `evidence/hsaco_gfx936/`、`hsaco_manifest.json`、`isa_audit.md` 反汇编指令桶；离线探针 `gemm_dumma.hip` 32 条 v_mmac | 生产库仅 9 内核解包；全量 HSACO 产物覆盖度未核齐；编号与仓库 A07 错位 |
| A08 GPU Runtime 行为仿真 | **部分达成** | `reports/runtime_sim_audit.md`、`rt_sim/runtime_sim.py`；显存分配器/Stream FIFO/Event 同步/OOM/设备丢失 5 域仿真；`triton_coverage.md` interpreter 自检 `False`（launch-failed） | 仿真通过≠真机通过；解释器路径未跑通设备执行 |
| A09/A11 gem5 / MGPUSim / 官方模拟器适用性 | **已达成（适用性评估）** | `reports/gem5_mgpusim_assessment.md`：结论 (b) 只能局部建模、不做 cycle-accurate；本机/集群均未装 gem5/MGPUSim/海光官方模拟器；llvm-mca 无 gfx936 调度表 | 交付物是“适用性结论”，不是模拟器搭建；替代为 Roofline 解析模型 |
| A10/A12 历史故障回放 | **已达成（CPU 层）** | 本人 `checks/test_a10_fault_replay.py`、`reports/a10_fault_replay.md`；commit `82d9cd0`；混跑通过（6 passed） | 故障回放限于 CPU 替身/进程层 |
| A11 glibc/ABI/容器可行性 | **部分达成** | `reports/glibc_abi_audit.md`（裸机 glibc 2.28 / GLIBCXX 3.4.25，venv 需 2.34/3.4.32，裸计算节点 venv 无法整体导入）；`reports/apptainer_feasibility.md`（部分可行；DTK 25.04.2β vs 26.04、残留 GLIBCXX 3.4.32 差异不可消除） | 容器内导入成功≠真机可执行；设备枚举/kernel launch/显存操作未做 |

### 11.2 第二阶段 B

| 节点 | 判定 | 证据 | 缺口 |
|------|------|------|------|
| B01 BoltOPs 集成（MoE/GDN） | **部分达成** | `reports/boltops_integration.md`；vendor `3425a21`（上游 8b2a68f，MIT）；selector `runtime/q4runtime/boltops_dispatch.py` 默认关/显式开/fail-closed（`ee28e3e`、`65a8200`）；`test_boltops_*` 11 passed | GDN 四算子仅 selector 层登记，生产调用点未接线；HSACO 未通；数值正确性待 16GB 卡 |
| B02 通用算子优化（GEMM/GEMV/GroupedGEMM/MoE-Decode/Router-TopK/RMSNorm/RoPE/Softmax/QSA/GDN/Conv1D） | **部分达成** | `ops/gfx906/src/` 多类源码（gemm/gemv/moe/gdn/qsa/router/conv/fuse/mtp/engram/ple）；`isa_audit.md`：生产库 v_mmac/v_mfma=0，矩阵乘由 `v_pk_fma_f32`（74，2.57%）承担 | 无真机性能/数值优化闭环；多数路径为候选/离线探针 |
| B03 微架构分析（CU/Wavefront/VGPR/SGPR/LDS/HBM/Cache/Occupancy） | **部分达成** | `isa_audit.md` 含 VGPR/SGPR/LDS/wavefront 表；探针 VGPR 243 逼近上限、LDS 18944B | Occupancy / HBM / Cache 多为静态或推算，未真机 profiling |
| B04 Roofline 性能模型 | **部分达成** | `reports/roofline_model.md`、`roofline/roofline_metrics.json`；Job `1397875`；形状 H=2048/V=248320/L=40/E=256/topk=8 | 解析上限推算非实测；compute/HBM peak N/A，吞吐/周期未实测 |
| B05 内存与显存规划（B15–B22） | **部分达成** | `reports/memory_audit.md`、`profile_run_budget.md`、`memory/budget.py`；Job `1397662` 10 passed；预算 weights 33.074 / KV 10.000 / GDN 递归态 3.838 GiB | 除注明外均仿真推算；分片/dtype/工作区尺寸待真机实测 |
| B06 TP2 切分 / 通信 / 重叠 / 同步（B23–B26） | **部分达成** | `perf_candidates/C06-06_comm_compute_overlap.json`；早期 G5 RCCL 探针 evidence（`rccl.json` all_reduce/all_gather_ok=true，256MB 2.4992ms / 107.41 GB/s） | TP2 切分、通信-计算重叠、同步原语真机未闭环；G5 为缩减形状早期探针 |
| B07 Tiny Qwen4 | **部分达成** | `ops_cpu/tiny_model.py`、`test_tiny_model.py`；`model_structure_audit.md`；Job `1397820` 17 passed | 两层随机权重路径；非真实模型前向 |
| B08 Meta / FakeTensor 结构校验 | **部分达成** | `model_structure_audit.md`、`b07_model_results.json`；meta device 随机张量、未加载权重；7 项结构断言 6 PASS（layers 40/experts 256/topk 8/KV heads 2/head_dim 256/vocab 248320） | 真实建图/dtype/分片落盘/显存占用待真机 |
| B09 逐层差分与变形测试 | **部分达成** | `reports/layer_diff_report.md`；Job `1397820`；随机权重两条 CPU 路径数学等价，两层 + logits 容差内（atol 1e-4 / rtol 1e-3） | 明示非真实权重精度验收；真机 GEMM/注意力数值待验 |
| B10 执行路径优化（Prefill/Decode/专家调度/连续批处理/MTP） | **部分达成** | `perf_candidates/` 旋钮规划（MoE backend / KV block / 并发 / MTP / graph capture）；MTP 1 层 drafter 配置存在 | 无 prefill/decode/调度/连续批处理的实测优化结论；未形成路径级提速证据 |
| B11 能力回归数据集与 Benchmark 准备 | **未达成** | 仅有 `ops_cpu/reference.py` CPU 参考与 tiny model；`find acceptance -iname "*dataset*"/*benchmark*` 无独立数据集/benchmark 套件落库 | 无成型回归数据集、无固定口径 benchmark 套件 |
| B12 Engram | **部分达成** | commit `9dde6be`；`engram_mtp_ple_audit.md`；13 tests；naive/vec 双推导、TP2 分片 mask；BF16 回环 max_abs 7.81e-3；2 kernel 离线编译 | 真机 gather 访存合并/表体带宽待卡 |
| B13 MTP | **部分达成** | commit `63dc8fe`；15 tests；`acceptance_stats` 接受率口径；整数控制流 naive/vec 逐元素一致；1 kernel | 真机批量扩展与流调度待卡；接受率未在真实服务测 |
| B14 算子融合 | **未达成** | `ops/gfx906/src/fuse/fuse_ops.hip`（326 行，router_fused/router_topk/rmsnorm/silu/combine/hc_fused 等内核）为源码占位 | 无 Python/运行时接线引用；无任何调用/数值/性能验收证据，未被回归或产品路径执行 |

### 11.3 第三阶段 C

| 节点 | 判定 | 证据 | 缺口 |
|------|------|------|------|
| C01 全量回归 | **部分达成** | `checks_c01/`、`slurm/c01_full_regression.sbatch`；Job `1397874`；driver 汇总 collected=355、**passed=347、failed=7、skipped=1**（作业 CANCELLED） | 未全绿；7 个失败未 triage 闭环（样例含 `test_crash_guard::test_summary_names_completed_and_failed`、`test_triton_interpret::test_interpreter_env_block_is_skipped_not_failed`、`test_state::test_failed_is_terminal_except_cleanup`） |
| C02 并发 / 压力 / 故障注入 | **部分达成** | `checks_c01/injection_summary.json`：normal/exception 等模式分类 `classification_ok=true`，退出类别/信号/返回码判定通过 | 并发 1/2/4/8/16 压测客户端、2h 守护循环、孤儿/死锁标记均待真机（runbook §9） |
| C03 生产入口与测试入口契约 | **部分达成** | `run_acceptance.sh`、`g0g9/runner.py`、`tools/g_gate/g_gate.py`；CPU 导入与编排契约在 | 真机服务契约（EngineCore/ZMQ/Worker）未验证 |
| C04 BF16 TP2 基线冻结 | **部分达成** | `perf_candidates.md` 基线旋钮表（tp2/bf16/util 0.95/预算合计 48.208 GiB/余量 12.573 GiB）；`boltops_perf_baseline.md` 为 BoltOPs **上游官方**实测锚点 | 本仓未在真机/16GB 卡复跑；自测基线数值未冻结，上游数据不可并入同口径对比 |
| C05 G0–G9 一键脚本 | **部分达成** | `run_g_gate.sh`、`run_perf.sh`、`run_acceptance.sh`；`g_gate` 15 passed；dry-run CPU 可跑 | 真机全量门禁未通过：G8 admission denied（free 59.67 < 60.78，缺 1.12 GiB/卡） |
| C06 性能候选与回退 | **部分达成** | `perf_candidates/` 9 个候选 JSON + `index.json`、`perf_candidates.md` | 候选为规划判断，不承诺数值；未实测项标 N/A，无实测回退验证 |
| C07 性能采集工具 | **部分达成** | `tools/g_gate/perf_collector.py`；`reports/perf/perf-20261211-053911.csv/.json/.md`，口径表齐备 | 真机 rocprof/rocprofv2/roctracer 接入待落地（runbook §9）；当前 dry-run 全 N/A |
| C08 最终报告与 Tag | **部分达成** | tag `gfx936-acceptance-v1` → `61c00df`（tag message: "CPU-side verified only"）；多份阶段报告落库 | 无汇总性最终验收报告；C 线真机未过，Tag 仅标记 CPU 侧状态 |

### 11.4 记分卡计数汇总

| 阶段 | 已达成 | 部分达成 | 未达成 |
|------|:------:|:--------:|:------:|
| A（11 项） | 4 | 6 | 1 |
| B（14 项） | 0 | 12 | 2 |
| C（8 项） | 0 | 8 | 0 |
| **合计（33 项）** | **4** | **26** | **3** |

> 说明：A05/A06/A09/A10 的“已达成”均限定在 CPU / 离线静态 / 适用性评估层；没有任何一项以真机算子跑通、真机数值正确或真机性能达标作为已达成依据。

---

## 12. 17 项真机准入清单评分

> 评分口径：**1 = 有现存证据产物支撑该条件满足**；**0 = 无证据 / 证据被明确判失败 / 仅脚本或配置就绪但未实测**。条目与标准来自 `reports/real_machine_runbook.md` §2。本轮未申请 GPU、未加载正式权重。

| # | 前置条件 | 节点 | 判定 | 依据 / 证据 |
|---|----------|------|:----:|-------------|
| 1 | 仓库可读、HEAD 明确、工作区干净 | A | **0** | HEAD 有记录，但 `git status --short` 存在他人 modified 与多个 untracked，工作区不干净 |
| 2 | DTK 环境可激活 | A | **0** | `tools/activate_q4env.sh` 探测 DTK 路径；未见 `source` 后 `hipcc --version` 激活成功的记录产物 |
| 3 | 固定解释器与 venv 依赖（torch/vllm） | A | **1** | `Q4PY=$HOME/.q4py/cpython-3.10.22.../python3.10` 存在；boltops json 记录 torch 2.10.0；venv310 含 vllm 0.32.0（容器内；裸节点 glibc 阻塞导入） |
| 4 | 算子库齐备（release/lib_gfx936 三 .so 符号可解析） | A | **1** | `release/lib_gfx936/` 三 .so 在；G2 `dlopen.json`：gemv/moe/gdn loaded=true，9 符号全部 true，probe arch gfx936 |
| 5 | 模型权重完整（~106 GiB + checksum 人工核对） | A | **0** | 未加载权重；无文件数/体量/checksum 人工核对记录 |
| 6 | RCCL 库定位 + `HSA_FORCE_FINE_GRAIN_PCIE=1` | A | **1** | G5 `rccl.json` RCCL 2.22.3；G8 `model.json` env_applied 含 `HSA_FORCE_FINE_GRAIN_PCIE` |
| 7 | 端口 8001 空闲 + 报告/证据/trace 目录可写跨节点共享 | A/B | **0** | 未见端口探测或跨节点可写性记录 |
| 8 | CPU 阶段可导入运行，G0/G7 CPU 可执行 | B | **1** | runner 导入与 G0/G7 回归/evidence 目录存在；CPU 节点可跑编排层 |
| 9 | 磁盘空间充足 | B | **0** | 未见磁盘余量评估记录 |
| 10 | 节点 NTP 同步 | B | **0** | 未见 NTP/时间同步核对记录 |
| 11 | 进程回收 / watchdog（残留/死锁可检测上报） | B | **1** | `proc_supervisor.py`/`test_cleanup_safety.py`/`test_proc_supervisor.py` CPU 路径通过；残留/孤儿/死锁有检测上报路径（真机守护循环待落地） |
| 12 | 双卡身份一致（同型号同 VRAM，卡数 ≥2） | C | **1** | G1 `hardware.json`：2× BW gfx936:sramecc+:xnack-，80 CU，63.98 GiB |
| 13 | 驱动 / HSA 运行时匹配、无 foreign 进程占卡 | C | **0** | 仅 rocminfo/torch 架构探针；无运行时版本匹配与 foreign 进程排查记录 |
| 14 | 显存余量满足 util 0.95（不得压低利用率凑数） | C | **0** | **明确失败**：G8 admission denied，free 59.67 GiB < required 60.78 GiB，short 1.12 GiB/卡（`20261211-011300-G8/model.json`） |
| 15 | 服务环境变量齐备（spawn/FAST/TRITON/FAULTHANDLER/FINE_GRAIN） | C | **1** | G8 `model.json` env_applied 含 `VLLM_WORKER_MULTIPROC_METHOD`、`QWEN4_MOE_FAST`、`QWEN4_MOE_TRITON`、`PYTHONFAULTHANDLER`、`HSA_FORCE_FINE_GRAIN_PCIE`（配置已置；服务未起来） |
| 16 | rocprof / rocprofv2 / roctracer 可用，计数与 trace 可落盘 | C | **0** | `which rocprof rocprofv2 roctracer` 均 NONE；runbook §9 列为待真机落地项 |
| 17 | 回环 `/v1/models` 返回 200、SSE 流式正常 | C | **0** | G9 服务未启动；无 OpenAI 兼容接口/SSE 验证记录 |

**当前准入分数：7 / 17。** 其中真机侧（#12–#17）仅 #12（双卡身份，早期探针）、#15（环境变量配置）记 1；#14 明确因显存不足被拒；#16/#17 无任何真机证据。CPU/登录侧（#1–#11）仅 #3/#4/#6/#8/#11 有证据，#1/#2/#5/#7/#9/#10 缺记录。

---

## 13. 口径复核（四条防混说）

逐条抽查新报告正文，核对以下四条是否被混说：

1. **「解释执行通过」≠「GPU 算子验证通过」** —— 未发现混说。`triton_coverage.md` 抬头明示“解释执行（CPU interpreter）通过 ≠ GPU 算子验证通过”；interpreter 自检记 `False`（launch-failed, InterpreterError），未包装成通过。
2. **「IR 层 mmac」≠「ISA 层 v_mmac」≠「真机跑了矩阵核」** —— 未发现混说。`boltops_integration.md:114-122` 分栏：IR `llvm.hcu.mmac` 4 条 vs ISA `v_mmac` 待真机（离线 0 条可得）；`isa_audit.md`/`matrix_core_finding.md` 明确 32 条 v_mmac 全部来自离线探针 `gemm_dumma.hip`，生产库 v_mmac/v_mfma=0，且标注离线静态、吞吐/占用/数值待真机。未把 IR 内建或离线反汇编计数写成真机矩阵核已跑通。
3. **「容器内导入成功」≠「真机可执行」** —— 未发现混说。`glibc_abi_audit.md`、`apptainer_feasibility.md` 明示“容器内跑过 ≠ 真机跑过”“禁止表述：容器验证通过即真机通过”；DTK 25.04.2β vs 26.04、GLIBCXX 残留差异记为不可消除。
4. **「仿真已验证」≠「真机已验证」** —— 未发现混说。`runtime_sim_audit.md` 明示仿真通过≠真机通过；`roofline_model.md`/`roofline_metrics.json` 标注 analytical upper-bound、NOT measured；`layer_diff_report.md` 声明随机权重对照非真实权重精度验收；`boltops_perf_baseline.md` 标注全部为上游官方实测、非本仓自测。

### 13.1 需提醒的近失项 / 风险点（不构成已坐实混说）

- **G3/G4/G5 早期探针为缩减形状**：`numerics.json` 中 MoE E=4/K=512/M=2、conv T=16/C=512，非真实 256 专家/2048 hidden 全配置；引用这些 rel_err / GB/s 时必须注明缩减形状，不能当作全配置真机验收数据。
- **`docs/TEST_REPORT.md` 第 8/9 行** vllm/vllm_fl “import PASS” 未标注 import-only（沿用 R3），属措辞缺口，建议补注。
- **`isa_audit` v_mmac=32** 为离线反汇编计数，虽已注明离线静态，但后续报告引用该数字时须避免被读成“已在 gfx936 实跑矩阵核”。

### 13.2 口径复核结论

抽查范围内未抓到把解释执行 / IR 层 / 容器导入 / 仿真推算写成真机通过的硬混说；四条边界在各报告抬头与结论段均有显式声明。残留风险集中在早期缩减形状探针数据的引用口径与个别旧文档措辞。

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
| R8 | 各在途 Agent / 仓库维护者 | 多 Agent 共用 index 导致 `3a38984` 三线改动混进同一 commit（见 §10） | 提交一律 `git commit --only -- <本人路径>` 并先 `git diff --cached --name-only` 核对；并行时用隔离 worktree 或串行化提交；禁止 `git add -A`/`git add .` | §10.4；`3a38984` 入库清单 |
| R9 | B 线各专项 | B11 回归数据集/Benchmark 未成型；B14 融合算子仅源码占位；A01 缺四账号材料 | 收尾前补齐独立回归数据集与固定口径 benchmark；接线融合算子并出数值/性能证据；补四账号历史成果对照 | §11.2 B11/B14；§11.1 A01 |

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
