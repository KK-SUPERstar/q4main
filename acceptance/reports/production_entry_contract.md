# C03 生产入口契约报告：生产/测试入口共享与分叉、GLIBC 矛盾判定

- 专项：C03 生产入口契约
- 日期：2026-12-10（CST）　HEAD：**caee2ad**
- 节点环境：glibc 2.28 / GLIBCXX 3.4.25 / CXXABI 1.3.11（登录节点与计算节点 [REDACTED_NODE]06 实测一致）
- 口径：**CPU 已验证**（源码/探针/ELF 扫描）／**静态审计**／**待真机**

## 1. 核心结论（先给判定）

1. **生产入口**：`venv310/bin/vllm serve <model> ...`（脚本 `launch_tp2_now.sh`，entrypoint `vllm.entrypoints.cli.main:main`）。
2. **测试入口**：`runtime/tests/` 直接调 `runtime/q4runtime/` 的 Controller/EnvSpec/StateMachine/Supervisor；`acceptance/g0g9/` 用一套并行的监督/注册/证据 harness（`proc_supervisor`、`proc_registry`、`crash_guard`）；`acceptance/ops_cpu`、`model`、`memory` 为纯 Python/numpy 参考计算与预算。
3. **共享**：仓库自研的进程监督、状态机、注册表、证据收集、env/hw 闸门逻辑在测试中有直接覆盖；vLLM 引擎/Worker/原生算子/HTTP 服务在测试里全部是 fake 或参考实现。
4. **GLIBC 矛盾判定（最关键）**：**裸节点（glibc 2.28 / libstdc++ 3.4.25 / CXXABI 1.3.11）上，生产入口起不来。** 不是 CLI 参数解析阶段失败，而是在 EngineCore/Worker/后端初始化阶段加载 `triton`、`vllm_fl/_C` 等原生扩展时 ABI 符号缺失。Python 层 `import vllm` 可过；完整 serve 链路在裸 OS 无法整体加载。详见第 4 节。
5. **Slurm 依赖**：产品路径 `src/ runtime/ ops/` 对 `SLURM/sbatch/squeue/sacct` 的命中数为 **0**（证据第 5 节）。Slurm 仅是研发设施，不进入产品代码路径。

## 2. 启动路径与入口对照

### 2.1 生产启动链路

```
venv310/bin/vllm
  → vllm.entrypoints.cli.main:main
  → 加载 vllm.platform_plugins（vllm_fl:register）→ register()
  → EngineCore 构造配置 → vllm.general_plugins（vllm_fl:register_model）
  → 分布式环境初始化（RCCL/TP2）→ Worker 初始化 → 模型加载 → 前向/profile_run
  → OpenAI 兼容 API 服务（0.0.0.0:8001，bearer，tool parser qwen3_xml）
```

插件注册点（`vllm_plugin_fl-*.dist-info/entry_points.txt`）：

```
[vllm.general_plugins]  fl = vllm_fl:register_model
[vllm.platform_plugins] fl = vllm_fl:register
```

### 2.2 测试入口链路

- `runtime/q4runtime/controller.py`：`Controller.start(argv)` 用 `proc.Supervisor.spawn("vllm", argv)` 拉起 vllm 子进程，轮询健康检查 `/health`，状态机记录 `ENV_CHECK → HW_CHECK → STARTING → WORKER_INIT → READY → SERVING`，失败落证据。
- `acceptance/g0g9/`：`fake_enginecore.run_scenario` 起多个 `fake_worker.py` 子进程，走 `proc_supervisor.SupervisedProcess` 做故障归属演练。
- `ops_cpu / model / memory`：参考算子、层差分、预算公式，纯 CPU。

## 3. 逐阶段共享 / 分叉对照

| 阶段 | 生产入口实际行为 | 测试覆盖 | 共享 | 分叉（"测试通过但生产失败"风险面） |
|---|---|---|---|---|
| **参数解析** | vLLM `main` 自己解析 CLI（host/port/TP/dtype/max-len/gpu-util/chat-template/tool-parser/engram-config/api-key）；默认值与校验在 vLLM 内部 | Controller 只接收 argv 列表透传；envcheck 校验 EnvSpec | argv 透传、env 变量透传 | **CLI flag 校验、默认值、API key 解析、tool-call parser 与 chat-template 绑定在测试中未被执行**；错误参数在生产才暴露 |
| **环境/硬件闸门** | vLLM 内部初始化设备；仓库 `Controller.preflight` 做 env 闸门 + hw 闸门（gfx936×2） | `runtime/tests/test_envcheck/test_hwcheck/test_controller` 直接覆盖 | 闸门规则、状态机、证据收集 | **vLLM 自身不校验 gfx936 双卡；hw 闸门只在仓库 Controller 路径生效**；直连 `vllm serve` 时设备枚举/驱动/HSA 初始化在测试中未触达 |
| **Worker 初始化** | EngineCore 经 `spawn` 拉起 Worker 子进程；分布式 init（RCCL all-reduce）；设备侧内存快照 | 测试不起真实 Worker；fake worker 仅模拟退出/故障 | 监督/超时/整组终止、故障归属思路 | **真实 Worker bootstrap、RCCL 通信、设备枚举、HSA 初始化在测试中全部缺失**；TP2 集合通信正确性待真机 |
| **模型加载** | 真实 checkpoint 加载；专家/词表/共享专家按维分片；KV cache、GDN 递归态、Engram/PLE 表分配 | tiny-consistency / 参考层差分 / 预算公式；无权重 | 结构审计、层差分、预算模型 | **权重分片口径、KV/GDN 态形状、显存驻留、OOM 边界在 CPU 未验证**；分片错误会把每卡权重推到约 66 GiB，载权重阶段即超限 |
| **算子调用** | MoE/注意力走 vllm_fl + FlagGems + triton/HIP 原生 kernel（`QWEN4_MOE_TRITON=1`） | ops_cpu 为参考解释实现；triton 解释用例 | 算子语义参考、MoE 路由参考 | **原生 kernel、Triton 编译、HIP kernel launch、gfx936 专属指令在测试中未执行**；数值正确性与性能待真机 |
| **API 服务** | OpenAI 兼容服务：0.0.0.0:8001、bearer（env key）、`--enable-auto-tool-choice`、`tool-call-parser qwen3_xml`、官方 chat template、engram cpu_offload=false | 测试不起 HTTP 服务 | — | **鉴权、tool-call 解析（XML 而非 JSON）、chat template 渲染、并发请求在测试中未覆盖**；空 tool_calls / 500 解析错误历史问题只在服务端暴露 |

### 3.1 仓库自研代码的复用关系

- `runtime/q4runtime/`：`state.py`（Phase 状态机）、`proc.py`（Supervisor/整组终止/孤儿查找）、`envcheck.py`、`hwcheck.py`、`evidence.py`、`controller.py`。生产 `Controller` 以 vllm 为被监督子进程；`runtime/tests/` 直接覆盖。
- `acceptance/g0g9/`：`proc_supervisor`、`proc_registry`、`crash_guard` 是**测试并行 harness**，与 `runtime/q4runtime/proc.py` 思路同源但代码独立；生产监督以 `runtime/q4runtime/proc.py` 为准。两套监督器都有 SIGTERM→宽限→SIGKILL 升级链，需在真机复核故障信号归属（见全量回归报告 5.1）。

## 4. GLIBC 矛盾：生产入口自 import 哪些模块、ABI 能否在裸节点加载

### 4.1 宿主基线（实测）

```
ldd --version → ldd (GNU libc) 2.28
/usr/lib64/libstdc++.so.6 → GLIBCXX_3.4.25（最高）, CXXABI_1.3.11（最高）
```

### 4.2 生产启动链路会拉起的原生扩展（源码追踪）

| 阶段 | 模块 / .so | 触发点 | ABI 硬需求（Verneed，超基线项） |
|---|---|---|---|
| 平台插件 `register()` | `vllm_fl/__init__`（triton import-compat，try/except ImportError） | vllm_fl 包导入 | triton 缺失被 try/except 兜住，但后续后端初始化仍会触达 |
| `_patch_custom_ops()` | `vllm._C` → `vllm_fl/_C.cpython-310-x86_64-linux-gnu.so` | register() 内尝试，`ImportError/OSError` 被捕获并记 debug | **vllm_fl/_C：GLIBC 2.32、GLIBCXX 3.4.32**（超基线） |
| 模型/后端初始化 | `triton/_C/libtriton.so`、`libproton.so`；`vllm_fl/dispatch/.../quantization.py`、`fused_moe` | Worker/后端初始化、MoE 路由 | **triton：GLIBC 2.29/2.34、GLIBCXX 3.4.30、CXXABI 1.3.13**（超基线） |
| 编译/图运行时 | `vllm_fl/_C`（`compilation/graph.py:151` `from vllm_fl import _C`） | 图运行时注册 | GLIBC 2.32、GLIBCXX 3.4.32（超基线） |

### 4.3 违规清单（`acceptance/checks_c01/abi_scan.out`，Verneed 硬需求）

**GLIBC > 2.28（7）**

| 需求 | 模块 |
|---:|---|
| 2.30 | `llguidance/_lib.abi3.so` |
| 2.32 | `vllm_fl/_C.cpython-310-x86_64-linux-gnu.so` |
| 2.34 | `cryptography/hazmat/bindings/_rust.abi3.so`（惰性） |
| 2.34 | `triton/_C/libproton.so` |
| 2.34 | `triton/_C/libtriton.so` |
| 2.34 | `triton/instrumentation/libGPUInstrumentationTestLib.so`（测试/插桩） |
| 2.34 | `triton/instrumentation/libPrintLoadStoreMemSpaces.so`（测试/插桩） |

**GLIBCXX > 3.4.25（5）**

| 需求 | 模块 |
|---:|---|
| 3.4.29 | `triton/_C/libproton.so` |
| 3.4.29 | `triton/instrumentation/libGPUInstrumentationTestLib.so` |
| 3.4.29 | `triton/instrumentation/libPrintLoadStoreMemSpaces.so` |
| 3.4.30 | `triton/_C/libtriton.so` |
| **3.4.32** | **`vllm_fl/_C.cpython-310-x86_64-linux-gnu.so`** |

**CXXABI > 1.3.11（2）**：`triton/_C/libproton.so`、`triton/_C/libtriton.so`（1.3.13）。

### 4.4 实测导入探针（CPU 登录节点）

| 探针 | 结果 |
|---|---|
| `import vllm` | 成功（映射 45 个 Q4SP .so：numpy/regex/torch 系；Python 层可过） |
| `import vllm_fl` | 不映射新 .so |
| `import vllm_fl._C` | 先缺 `libglog.so.1`；lddd 另报 `GLIBC_2.32`、`GLIBCXX_3.4.32` not found |
| `import triton` | 挂在 `libtriton.so` 缺 `GLIBC_2.29`（另有 GLIBCXX 3.4.30 / CXXABI 1.3.13） |

### 4.5 判定：能起 / 起不来 / 视 X

**判定：裸节点（glibc 2.28 / GLIBCXX 3.4.25 / CXXABI 1.3.11）起不来。**

- **CLI 阶段可过**：`import vllm`、参数解析不触上述原生扩展；vLLM 核心用 `HAS_TRITON` 占位符兜住 triton 缺失。
- **EngineCore/Worker/后端初始化阶段失败**：本基线 `QWEN4_MOE_TRITON=1`、MoE 走 vllm_fl fused_moe/FlagGems，Worker 初始化必然拉起 triton 与 `vllm_fl/_C`；二者在裸 OS ABI 超基线，加载即报符号缺失。`vllm_fl/_C` 的 import 在 `_patch_custom_ops` 被 try/except 捕获，但它注册的原生算子在推理时不可用，回退到纯 schema 注册不等于可运行。
- **"视 X"的条件**：
  - 若模型/后端实际不触达 triton 与 `vllm_fl/_C`（纯 dense、无 MoE fast/triton 路径），部分链路可能降级启动；**本 Qwen4-35B-A3B MoE 基线不满足该条件**。
  - 若运行环境提供 glibc ≥ 2.34、libstdc++ ≥ 3.4.32、CXXABI ≥ 1.3.13（容器/工具链环境），原生扩展才可加载；容器内 libstdc++ 3.4.30 仍缺 3.4.32，需补高版本 libstdc++ 或确认 `vllm_fl/_C` 不被加载。
- **DTK 26.04 用户态与 q4_ops 在裸机 2.28 ABI 可加载**（GLIBC ≤ 2.28、GLIBCXX ≤ 3.4.22、CXXABI 1.3.11）；卡点集中在 venv 原生扩展。

### 4.6 待真机确认

1. 真机宿主 glibc / libstdc++ / CXXABI 小包版本是否与登录/计算节点一致。
2. 真机上 `vllm_fl/_C` 是否被实际加载；若加载，其 GLIBCXX 3.4.32 在裸机/容器内均缺。
3. triton 编译链路与 HSA 初始化在 gfx936 真机的导入结果。

## 5. Slurm 依赖核查（产品路径 0 命中）

命令：

```
grep -rn 'SLURM\|sbatch\|squeue\|sacct' src/ runtime/ ops/
```

结果：**0 命中**（证据 `acceptance/checks_c01/slurm_grep.txt`，空文件即 0 命中）。Slurm 脚本只存在于 `acceptance/slurm/`，属研发设施，不被 `src/ runtime/ ops/` 产品代码引用。

## 6. 待真机项汇总

1. vLLM 引擎/Worker/RCCL 在 gfx936 双卡的初始化与设备枚举。
2. 真实权重分片、KV/GDN 态、Engram/PLE 显存驻留实测。
3. MoE/注意力原生 kernel 数值正确性与性能。
4. API 服务鉴权、tool-call（XML）解析、chat template 端到端行为。
5. 裸 OS vs 容器环境的 ABI 边界（glibc/libstdc++/CXXABI 版本对齐）。
