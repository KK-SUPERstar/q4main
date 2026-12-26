# A10 历史故障回放台账

- 仓库：`/hpc/home/__HPC_USER__/q4main`，main 分支
- 回归用例：`acceptance/g0g9/checks/test_a10_fault_replay.py`（文件名前缀 `test_a10_`）
- 覆盖范围：4 个历史修复提交，6 条强断言用例（3469890、4e3bbb9 各拆两条）
- 档位声明：全部为 **CPU / 静态 / 仿真** 覆盖；不申请 GPU/DCU，不加载正式模型权重，不打开设备。伪造的 `/proc` 形状树与 `FakeProc` 只用于钉住身份判定与进程状态语义。

## 目录归属现状（R7）

- 共享 FS 上真正 root 占用、不可写的遗留目录是 `acceptance/g0g9/tests_rootlegacy_0121/` 与 `acceptance/g0g9/sim/`（`root:root 755`）；原先被改名的 root 遗留测试目录即前者。
- 本监督者新建的 `acceptance/g0g9/tests/` 归属 `__HPC_USER__:__HPC_USER__ 775`，实测可正常写入（在其中 `touch` 探针文件成功后删除）。但 `.gitignore:17` 仍把 `acceptance/g0g9/tests/` 标为 root-owned legacy，导致该目录被忽略、文件需 `-f` 才能跟踪。
- 为与其余 CPU 回归检查一致、落到非忽略的收集目录，本批 6 条用例已从 `tests/` 迁到 `acceptance/g0g9/checks/test_a10_fault_replay.py`（保留 `test_a10_` 前缀）；`tests/` 目录下不再保留本监督者的测试文件。`checks/__init__.py` 中“tests/ 归 root 所有”的注释已过时，建议维护者随 R7 一并更新。

## 用例清单与结果

| 提交 | 用例 | 断言强度 | 结果 |
|------|------|----------|------|
| `749540f` | `test_replay_749540f_liveness_state_not_proc_presence` | 状态位判定 + 受保护匹配口径 | PASS |
| `3469890` | `test_replay_3469890_poller_enforces_timeout_and_keeps_flag` | 轮询路径可触发超时 + 标记持久化 | PASS |
| `3469890` | `test_replay_3469890_handler_exit_still_names_the_signal` | 143 退出仍回填信号 15、标记 handler 退出 | PASS |
| `d4f1182` | `test_replay_d4f1182_only_exit_phases_count_completed` | 失败阶段不得进入 completed_stages | PASS |
| `4e3bbb9` | `test_replay_4e3bbb9_await_exec_blocks_until_divergence` | 等到命令行分叉才登记；提前退出返回 False | PASS |
| `4e3bbb9` | `test_replay_4e3bbb9_missing_cmdline_is_gone_not_protected` | 缺 argv 归 gone，不得归 refused/protected | PASS |

实测命令（登录节点，CPU，0.80s，未提交 Slurm 作业）：

```
cd /hpc/home/__HPC_USER__/q4main
source tools/activate_q4env.sh >/dev/null 2>&1
PYTHONPATH=$PWD:$Q4SP:$PWD/acceptance PYTHONDONTWRITEBYTECODE=1 \
  $Q4PY -m pytest -q --no-header -p no:cacheprovider \
  acceptance/g0g9/checks/test_a10_fault_replay.py
# ...... 6 passed in 0.80s
```

混跑（同一 pytest 进程，`checks/` 全量 + `tests/`，无 `--ignore`）：

```
$Q4PY -m pytest -q --no-header -p no:cacheprovider \
  acceptance/g0g9/checks acceptance/g0g9/tests
# 138 passed, 1 skipped in 75.36s  （多轮复跑同口径，见下节）
```

---

## 故障台账

### 1. `749540f` — 按进程状态判活，而不是按 /proc 是否存在

- **完整哈希**：`749540fc2c838032509541f7a07c32bb59c94d47`
- **改动文件**：`acceptance/g0g9/proc_guard.py`（+82/−20）

**故障现象**
- 被杀死的子进程在父进程回收前一直留在 `/proc/<pid>` 里；旧实现用 `os.path.exists('/proc/<pid>')` 判活，于是每次成功的清理都被误报为“进程仍存活”，cleanup 报了一个并未发生的失败。
- 受保护名单按子串任意位置匹配：worker 的临时状态文件落在 `/tmp/pytest-of-<user>/` 下，子串 “pytest” 把合法子进程误判为受保护，清理静默不动作。
- sshd 把命令行改写成 `sshd: user@pts/1`，`basename` 得到 `sshd:`，末尾冒号不剥掉就永远匹配不上受保护表。

**根因**
- 存活判定依赖路径存在性，而不是内核进程状态；受保护判定依赖任意位置子串匹配，而不是 argv[0] 可执行文件名。

**修复方式**
- 新增 `proc_state()` / `alive()`：读 `/proc/<pid>/stat` 的状态位，`Z`（僵尸）、`X`（拆除中）判为已死，条目缺失判为已死。
- `is_protected()` 改为按 argv[0] 的 basename（剥尾部冒号）匹配；`python -m <module>` 走受保护模块表；路径提示词（doubao/agent_mode//mcp/）单独处理；空 argv 不再当作受保护。

**回归断言（再出现就红）**
- 伪造 `/proc` 树：`R` → `alive() is True`；`Z`、`X`、缺失条目 → `alive() is False`。
- `python3 worker.py --state /tmp/pytest-of-user/run1/x.json` 不得受保护（旧子串 bug 会判 True）。
- `sshd: user@pts/1` 必须受保护（冒号剥掉后 basename=`sshd`）。
- `python -m pytest ...` 受保护；`python3 worker.py` 不受保护。

**档位**：CPU + 伪造 `/proc` 形状树，静态/仿真，无卡。

### 2. `3469890` — 轮询路径也必须能执行超时，且超时标记不丢

- **完整哈希**：`346989067ab502e523a801e932d14b4d7e6d1611`
- **改动文件**：`acceptance/g0g9/proc_supervisor.py`（+51/−1）

**故障现象**
- 截止时间只在 `wait()` 内部检查；轮询退出的调用者在子进程存活期间永远到不了 `wait()`，挂死的 worker 就能活过 timeout。
- `timed_out` 是局部变量，跨外部路径后丢失；超时后退出归因可能丢掉 `supervisor:timeout`。
- 装了 SIGTERM 处理器的子进程以 `128+n`（143）退出，只看 returncode 会丢掉“被信号 15 杀掉”这一事实。

**根因**
- 超时强制手段不可从轮询循环到达；超时标记未持久化；退出原因不能只靠 returncode，需结合退出快照。

**修复方式**
- 新增 `ensure_timeout()`：非阻塞，`poll() is None` 且超过 `started_at + timeout` 时置 `_timed_out=True` 并终止整组。
- `wait()` 读取持久化的 `self._timed_out`；超时归因固定为 `supervisor:timeout`。
- 退出快照中的 `exit_signal` 在 `rc >= 128` 且无信号号时回填 `signal_no`，并标记 `exited_via_handler`；快照记录的 stage/failure/reason 进入 `info.notes["snapshot"]`。

**回归断言（再出现就红）**
- 截止时间未到：`ensure_timeout()` 返回 False，不调用终止，`_timed_out` 保持 False。
- 截止时间已过、子进程仍在：`ensure_timeout()` 返回 True，`_timed_out=True`，`terminate_group` 被调用。
- FakeProc 退出码 143、快照 `exit_signal=15`：`signal_no == 15`、`exited_via_handler is True`、`notes["snapshot"]["stage"] == "G3"`。

**档位**：CPU + FakeProc 仿真，无卡。

### 3. `d4f1182` — 只有 exit 阶段才算完成阶段

- **完整哈希**：`d4f11827dc4a44ec2c75ac6c9cc5d36746079fa7`
- **改动文件**：`acceptance/g0g9/crash_guard.py`（+4/−1）

**故障现象**
- `summary()` 把“有耗时”的阶段也算完成；一个抛异常的阶段既出现在 `completed_stages` 里，又是失败点，掩盖了真正出问题的那一步。

**根因**
- 完成判定用“是否有 duration”，而不是“是否出现过 exit 事件”。

**修复方式**
- `completed_stages` 必须存在同名的 `exit` 事件；`fail` 事件不计完成。

**回归断言（再出现就红）**
- enter `stage-A` 后 `fail`：`completed_stages` 不含 `stage-A`，`failed_stage == "stage-A"`。
- enter `stage-B` 后 `exit`：`completed_stages` 含 `stage-B`，仍不含 `stage-A`。

**档位**：CPU 纯内存对象，无卡。

### 4. `4e3bbb9` — 登记前等到 exec；缺 argv 算 gone，不算受保护

- **完整哈希**：`4e3bbb91e0f9562befa4f4d4c874aa7a4bddd890`
- **改动文件**：`acceptance/g0g9/proc_guard.py`、`acceptance/g0g9/proc_supervisor.py`、`acceptance/slurm/cpu_regression.sbatch`（+42/−2）

**故障现象**
- `Popen` 在 `execve` 前返回；此窗口内子进程仍带父进程 argv，`/proc/<pid>/cmdline` 报的是 spawn worker 的 pytest/agent 命令。若此时登记，清理读到的就是过期 argv，把自己的 worker 误判为受保护、拒绝杀掉。
- 读不到命令行的记录旧实现归进 refused（受保护），等于告知调用者“别动它”，即便它其实已经没了。
- 单条 pytest 下这个窗口太短难复现；四个套件争一个核时稳定复现。Slurm 作业把并发阶段重复三轮以保持该窗口在测。

**根因**
- 登记早于 execve；缺失 argv 被折叠成“受保护”这一错误结论。

**修复方式**
- `_await_exec()` 阻塞到子进程命令行与父命令分叉；分叉后再 `refresh_cmd` 刷新标签；子进程提前退出则返回 False。
- 身份判定层：缺失条目归 `GONE`，不可读归 `UNKNOWN`，都不允许落进 refused；所有权只认 `(pid, starttime)`。

**回归断言（再出现就红）**
- `_await_exec`：先沿用父命令行、exec 后分叉 → 等到分叉返回 True；子进程提前退出（poll 非 None）→ 返回 False，不硬等。
- 注册表记录对应 `/proc` 缺失的 pid：进入 `gone`，不进 `refused`、不进 `plan`；`verdict() == GONE`。

**档位**：CPU + FakeProc + 身份判定仿真，无卡。

---

## 混跑缺陷根因与处置（A05 反馈）

### 现象

A05 的 `a05_instrument.sbatch` 以 `--ignore=.../tests/test_a10_fault_replay.py` 把本批用例排除，备注为“跨文件顺序导致 2 处 `_FakeProc` 缺 `pid` 失败”。单跑本批 6 条全绿，与其他用例同进程混跑时变红。

### 根因定位（三条假设逐一排除）

1. **替身字段不全（成立，主因）**：早期 WIP 的 `_FakeProc` 只按当条用例直接读到的字段搭建，是个“逐字段补全”的局部替身，而不是 `subprocess.Popen` 的完整替身。两条 supervisor 路径会读 `proc.pid`：
   - `wait()` 构造 `ExitInfo` 时 `pid=self.proc.pid`（`proc_supervisor.py:264`）；
   - `_await_exec()` 里 `_read_cmdline(self.proc.pid)`（`proc_supervisor.py:173`）。
   这两条路径在局部替身上去取 `pid` 即抛 `AttributeError: '_FakeProc' object has no attribute 'pid'`。单跑只命中不读 `pid` 的超时/轮询用例，混跑时两条路径都被走到，于是变红。
   - 复现（在远程用只保留 `poll/returncode/wait`、不带 `pid` 的旧替身脚本上跑这两条路径）：
     ```
     A AttributeError: 'OldPartialProc' object has no attribute 'pid'
     B AttributeError: 'OldPartialProc' object has no attribute 'pid'
     ```
2. **模块级可变状态被前序用例污染（排除）**：本批模块不持有任何可变模块级全局；`Registry` 实例、`SupervisedProcess` 对象都是用例内局部对象。唯一的跨用例补丁是 `proc_supervisor._read_cmdline`，由 pytest 的 `monkeypatch` fixture 打桩，用例结束自动还原，不留下跨用例绑定。
3. **import 顺序导致 monkeypatch 未生效（排除）**：`_read_cmdline` 在模块命名空间内、调用时解析，fixture 补丁无论收集顺序都生效；`monkeypatch` 拆卸后恢复原绑定，不存在顺序相关的漏桩。

### 处置

- `_FakeProc` 补成完整进程替身：补齐 `pid`/`ppid`/`starttime`/`status`/`cmdline`，以及 `poll`/`wait`/`send_signal`/`terminate`/`kill`/`communicate` 与 `stdout`/`stderr`；未建模的字段经 `__getattr__` 显式抛 `AttributeError`，不再静默返回 `None`。
- 未删任何测试、未加 skip、未放宽断言；6 条回归断言保持不变。
- 混跑实测（同一 pytest 进程，`checks/` 全量 + `tests/`，无 `--ignore`）：

| 轮次 | 结果 |
|------|------|
| 混合 run 1 | 138 passed, 1 skipped in 62.15s |
| 混合 run 2 | 138 passed, 1 skipped in 64.45s |
| 混合 run 3 | 1 failed（见下注）, 137 passed, 1 skipped in 75.67s |
| 混合 run 4 | 138 passed, 1 skipped in 75.36s |
| 混合 run 5 | 138 passed, 1 skipped in 75.32s |

> 注：唯一一次失败落在共享套件 `checks/test_proc_supervisor.py::test_sigsegv_is_signalled_and_has_fault_output`，`assert 9 == 11`（segv 子进程在整组并发争用下被超时升级 SIGKILL，`returncode=-9`、`exit_kind=timeout`）。该用例隔离单跑 8/8 通过；本批替身不 spawn 真机子进程、不持线程，与该争用超时无关。属共享套件在 1 核争用下的时序敏感项，不在本监督者边界内，未改动他人测试。

## 反向验证（红 → 绿）证据

对象：`d4f1182` 用例 `test_replay_d4f1182_only_exit_phases_count_completed`。

1. **基线绿**：6 passed（见上）。
2. **故意把修复改坏**：把 `crash_guard.py` 的 `summary()` 恢复成旧逻辑——
   `"completed_stages": [n for n in entered if n in durs]`（用 duration 判定，而非 exit 事件）。
3. **复跑该用例 → 红**：

```
 FAILED acceptance/g0g9/checks/test_a10_fault_replay.py::test_replay_d4f1182_only_exit_phases_count_completed
 tmp_path = ...
     guard.enter("stage-A")
     guard.fail("stage-A", RuntimeError("boom"), started_at=1000.0)
     summary = guard.summary()
>    assert "stage-A" not in summary["completed_stages"]
E    AssertionError: assert 'stage-A' not in ['stage-A']
acceptance/g0g9/checks/test_a10_fault_replay.py:179: AssertionError
1 failed in 0.61s
```

   失败信息证明：旧逻辑把失败阶段 `stage-A` 算进了 `completed_stages`，回归用例确实会红。
4. **恢复**：从备份还原 `crash_guard.py`，`md5sum` = `1f09d526a52712fed0b59fae7361fe38`（与改动前一致），`git diff --exit-code acceptance/g0g9/crash_guard.py` 无输出（干净）。
5. **复跑 → 绿**：`6 passed in 0.29s`。

结论：该回归不是空壳——修复被回退时用例变红，修复在位时变绿。其余三条故障的断言均直接钉住对应不变量（状态位、超时可达性、exit 事件、分叉/缺失归类），故障复发即失败。

## 未覆盖与限制

- 四条故障都依赖进程生命周期；无卡环境下以伪造 `/proc` 树与 FakeProc 覆盖身份/状态/超时语义，未在真实 DCU 节点上复现 fork/exec 竞态窗口。真实并发下的 exec 窗口稳定性仍以 `cpu_regression.sbatch` 的并发三轮回归为准。
- 3469890 的“超时后整组终止”在仿真层只验证了 `terminate_group` 被调用与标记持久化；真实进程组信号行为需真机节点复核。
