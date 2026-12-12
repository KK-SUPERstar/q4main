# Qwen4 gfx936 生产软件栈集成整改报告（CPU 阶段）

> 提交：`a8eb71b`（main，183 commits）｜证据基线：`EVIDENCE_20261212`（2026-12-12 serve6 真机 8-token 实测）
> 约束全程遵守：GPU/DCU=0、未连接真机、未复制环境/迁移权重、未重启服务、未用 CPU 结果冒充真机验收。

## 一、安装态验收报告

| 检查 | 整改前 | 整改后 |
|---|---|---|
| overlay 覆盖 | 7 文件（仅算子实现） | **14 文件**（+6 个接线文件：model.py / __init__.py / qwen_gdn_linear_attn / unquantized_fused_moe_method / routed_experts / logits_processor） |
| 只在安装态的文件（可复现性断点） | **6 个** | **0 个** |
| 安装幂等性 | 手工 patch 就地改 | `tools/install_overlay.py --check`（14/14 SAME）+ MANIFEST（绑定仓库 commit） |
| 伪造 SONAME 别名 | `libs/alias/libglog.so.1 → torch hashed soname` | **已删除**，abi_audit 增加 `FAIL_FORBIDDEN_SHIM` 拦截 |
| 原生模块失败可见性 | DEBUG 级吞掉（日志无痕） | `native_probe.py` 显式四级诊断（NOT_PRESENT / MISSING_DEP / ABI_MISMATCH / SILENT_SWALLOW） |
| 自研 `.so` 安装态 | 0 个（运行时读研发仓库） | **8 个** 装入 `amd/lib/`，MANIFEST 记 sha256；解析顺序 INSTALLED 优先 |
| 启动 ABI 预检 | 无 | `abi_preflight.py` A1–A4 + 启动脚本强制（失败 `exit 3`） |
| 冻结运行库可用性 | 未在容器内实测 | 容器内 7/7 导入 OK；抽掉 glog 精确复现缺失（对照实验） |

关键修复：MoE 自研核从未加载的最终真相是——Qwen4 走 **monolithic 路径**（`apply_monolithic`），`forward_native` 里的 `Q4_MOE_FUSED_DISPATCH` 是死接线。本轮完成三处真实接线，`install_state.py` 实测**死代码 0 / 接线 7 OK / 标记 8 OK / overlay 14 SAME**：

1. `forward_native`：删除 `shared_experts is None` 排除条件，改为 `Q4_MOE_SHARED_COMPAT` 兼容分支——routed 走自研核、shared 走 `compute_shared_sync` 框架原生前向，同步不可用时显式回退（记录 last_reason），**不丢 shared、不静默**。
2. `apply_monolithic`：`Q4_MOE_MONO_DISPATCH` 快路径——`moe_monolithic_guard` 严格子集守卫（[1,H]×bf16×权重存在×routing 属性白名单×融合行=1）→ `moe_monolithic_attempt`（topk+softmax bf16 → routed 自研核 → 共享末行同步）→ 失败显式回退 `moe_kernel` 原路径。**原守卫完整保留，未删除任何判断**。
3. `model.py`：`Q4_DISPATCHER_BOOT_CHECK` 启动校验，Dispatcher `verify_plan()` 进入真实启动链（R01 转化消费点，消除 dead）。

融合共享专家"末行"的行索引约定与 `num_experts_per_tok` 取值为 CPU 侧实现口径，真机验收时数值差分确认（BLOCKED-HW）。

## 一·补：本轮（ABI 恢复 + 全量盘点）新增结论

| 项 | 上轮状态 | 本轮状态（有实测证据） |
|---|---|---|
| 冻结运行库 | 只有 ABI_FREEZE 文档口径，`libglog.so.1` 被当作"别名问题" | **真实补齐**：glog 0.6.0 源码构建（SONAME 由上游写入）+ msgpack-c；容器内 7/7 模块导入成功，对照组精确复现 `libglog.so.1` 缺失 |
| 伪造 SONAME | 删除 `libs/alias` 但门禁仍按"出现同名文件即失败"判定 | 语义化：**同名文件解析出的实体必须自证 SONAME**；跨包改名桩才判 FAIL |
| 自研库安装态 | `site-packages` 内 **0 个** `.so`，运行时从研发仓库取 | `install_overlay` 同时安装 **8 个 `.so`** + MANIFEST 哈希；`_libresolve` 令 INSTALLED 优先，来源可取证 |
| 启动 ABI 预检 | 无 | `abi_preflight.py` A1–A4 强制前置，失败 `exit 3`；容器内 `start_hygon.sh --check` 实测 **START_CHECK_OK**（Slurm 1408284） |
| 算子盘点 | 5 行（仅热点） | **13 条台账**：4 ACTIVE 内核 + 4 Python 生产模块 + 1 UNWIRED + 3 SUPERSEDED + 1 ARCH_LEGACY |
| 门禁复盘 | 无逐缺陷归因 | `docs/GATE_RETRO_30.md`：7 类缺陷 → 遗漏层 → 永久回归逐一对应 |

## 二、生产调用链覆盖矩阵（六级证据）

| 算子 | 层级 | L1 | L2 | L3 | L4 | L5 | L6 | 结论 |
|---|---|---|---|---|---|---|---|---|
| gdn_conv_scan | ACTIVE | OK | OK | OK | OK | UNKNOWN | PASS | 真机已加载（执行待 profiler） |
| moe_monolithic | ACTIVE | OK | OK | OK | NOT_LOADED | FALLBACK | PASS | 接线就绪 → BLOCKED-HW |
| head_gemv_nt | ACTIVE | OK | OK | OK | OK | UNKNOWN | PASS | 真机已加载（执行待 profiler） |
| hc_mix | ACTIVE | OK | OK | OK | NOT_LOADED | UNKNOWN | PASS | 接线就绪 → BLOCKED-HW |
| decode_dispatcher / moe_shared / lib_resolver / custom_ops | ACTIVE | OK | N/A | OK | N/A | — | PASS | Python 侧已接线，随启动链生效 |
| gdn_decode_fused | UNWIRED | OK | OK | NONE | — | — | — | 登记在册（decode_a/b/c 无调用点） |
| gdn_fp32 / gemv_fp16 / moe_fp16 (legacy) | SUPERSEDED | OK | OK | NONE | — | — | — | 已被 BF16/融合实现取代（有依据） |
| gfx906 研究内核（QSA/PLE/MTP/…） | ARCH_LEGACY | OK | N/A | NONE | — | — | — | 非 gfx936 生产件 |

真机实测（serve6）：`libq4gdncs.so`、`libq4gemv_bf16_nt.so` 进入 TP0/TP1；`libq4moe_bf16.so`、`libq4hc_gemv.so` 未加载；6 个热点算子（topk_softmax / silu_and_mul / rotary_embedding / moe_sum / moe_align_block_size / invoke_fused_moe_triton_kernel）全部命中 `reference.torch`。

## 三、动态库依赖报告

自研库（release/lib_gfx936，4 个）：静态审计缺 `libgalaxyhip.so.5`，由真机 `/opt/dtk/env.sh` 的 LD_LIBRARY_PATH 提供——真机实测 gdn/gemv 已成功 dlopen，证明运行路径可解析；hc/moe 未加载属**接线/守卫问题**，非依赖问题。

`vllm_fl._C`（FlagOS 原生扩展）：**三重阻塞，真机实测无法加载**
- `libglog.so.1` 缺失（镜像只有 so.0/0.4.0 + torch 自带 hashed soname）
- `GLIBCXX_3.4.32` 需求 vs 系统 libstdc++ 最高 3.4.30
- `libtorch*.so / libc10.so` 缺 RUNPATH（不随 venv 解析）

`vllm._C / _C_stable_libtorch / _rocm_C / amdsmi`：venv 内不存在对应 .so（NOT_PRESENT），vLLM 官方 ABI 未提供；FlagOS 侧 `vllm_fl._C` 受上列三重阻塞。**修复路径**：恢复 ABI_FREEZE 冻结运行库（真实 glog.so.1 + libstdc++.so.6.0.32 前置 + torch/lib RUNPATH），**禁止伪造 SONAME 软链**——该运行库属于下一轮真机验收的安装前置，CPU 阶段不产生新库。

## 四、缺陷回归测试结果（GQ19 安装态层）

`tools/gq_gate.py --layer install` → `all_pass: true`；`tests/install` **31/31 全绿**：

- `test_abi_preflight.py`（4 例）：冻结件哈希、glog 必须是真实库、release 目录禁软链、安装态 `.so` 哈希一致
- `test_libresolve.py`（3 例）：ENV→INSTALLED→REPO 顺序、无 env 时 INSTALLED 优先、来源/失败可取证
- `test_monolithic.py`（8 例）：monolithic 守卫接受/多 token 拒绝/无核拒绝/权重缺失拒绝、routing 子集 topk+softmax 等价、快路径 vs fp32 参考 ≤5e-3、共享专家恒参与（末行语义）

- `test_moe_shared_math.py`（6 例）：内核等价 vs fp32 参考 ≤2.5e-3、h 舍入是唯一差异来源、routed+shared 组合等价、TP2 行并行归约等价、守卫显式拒绝、回退必须记录 last_reason
- `test_dispatcher_real_call.py`（3 例）：**真实调用** `static_plan()/verify_plan()`（非 Mock），census 算术自洽、DISPATCH_TABLE 完整
- `test_abi_gate.py`（3 例）：仓库无伪造 SONAME、审计工具能抓 shim、真实 release 库可审计
- `test_prod_config_consumed.py`（4 例）：引擎参数由求解结果派生且与出处一致、**bash 真实消费**（dry-run 输出 = 派生参数）、MTP 阈值表真实查表决策、来源资产全部可解析

## 五、E11：R01–R11 数学成果生产转化矩阵

详见 `docs/E11_MATH_TO_PROD_MATRIX.md`。汇总：

| # | 转化状态 | 说明 |
|---|---|---|
| R01 DAG | **WIRED（启动链）** | LAUNCH_CENSUS 固化为 Dispatcher 常量；`model.py` 启动即调 `verify_plan()`（Q4_DISPATCHER_BOOT_CHECK），install_state 死代码 0 |
| R02 Roofline | WIRED（配置） | perf_budget 进入 prod_config，PREDICTED 标记 |
| R03 Graph | BLOCKED-HW | 门控就绪；capture 验收脚本就绪，缺真机 |
| R04 融合 | WIRED（GDN 实测加载） | HC 待真机复核 |
| R05 Persistent | 废弃（有依据） | cfgdn_semantics：单 token 收益=0 |
| R06 MoE | **WIRED（双路径生产接线）** + BLOCKED-HW（真机加载） | monolithic 快路径 + shared 兼容分支已接入 `apply_monolithic`/`forward_native`，install_state 接线 7 OK、死代码 0 |
| R07 RCCL | 部分 WIRED | TP2 归约语义 CPU 验证；重叠调度 BLOCKED-HW |
| R08 显存 | WIRED（配置） | 0.92/8192 由 admission 求解固化 |
| R09 MTP | WIRED（决策表） | 阈值查表入 prod_config；控制器接入 BLOCKED-HW |
| R10 寻优 | WIRED（配置） | 引擎参数唯一事实来源，启动脚本真实消费 |
| R11 门禁 | WIRED | GQ19 安装态层上线 |

## 六、剩余真机校准清单（下一轮验收申请范围）

1. **ABI 运行库前置**：真实 glog.so.1 + libstdc++ 3.4.32 + torch/lib RUNPATH（安装前置，不涉及改代码）
2. **MoE/HC 运行时验证**：libq4moe_bf16.so / libq4hc_gemv.so 进入 TP0/TP1 maps + dispatch 命中统计 + 数值差分
3. **Graph capture**：VLLM_FL_HYGON_GRAPH=1 + _C 加载成功后 capture/replay 实测
4. **性能校准**：单用户端到端生成速率（基线 1.19 tok/s），逐算子带宽实测，100+/200 tok/s 目标核验
5. **MTP 控制器**：接受率实测 → 阈值表校准 → 状态回滚验证
6. **纯文本初始化隔离**：config 声明 text-only 后验证 MultiModalBudget 不再构建
7. GPU1 712W/0% 空转异常核查（硬件/驱动层面）

## 七、本轮结论

软件栈集成整改（CPU 可完成部分）**已全部完成**：14 文件 overlay 与安装态逐字节一致、MoE 共享专家路径接入、ABI 伪造别名清除、原生模块失败显式化、数学求解结果经 prod_config 进入真实启动决策链、16 项安装态回归全绿并挂入门禁。此前全部必要组件已装配到同一可复现、可部署的软件版本（main `a8eb71b`），**满足 E11 结束条件**；下一轮真机验收申请待授权。

## 2026-12-12 收口：安装态可复现性与 HC 归因（CPU 阶段最终结论）

### 1. 真机证据与仓库不可对齐（新发现，已上门禁）

对真机证据 `15_sha256_installed.txt` 的 6 个文件逐一比对 `git HEAD:production_overlay/...`：

| 文件 | 真机 sha256 前 8 | 与仓库历史 |
| --- | --- | --- |
| `qwen4_exp/__init__.py` | `8cf06cea` | 一致 |
| `amd/hyperconnection.py` | `e092eda8` | 一致 |
| `mamba/gdn/qwen_gdn_linear_attn.py` | `6c9214a3` | 一致 |
| `amd/model.py` | `3621efe7` | **不在任何提交中** |
| `fused_moe/unquantized_fused_moe_method.py` | `c2f68483` | 早于 `982f36a` 的旧版 |
| `logits_processor.py` | `e25910be` | 早于 `a8eb71b` 的旧版 |

结论：真机那一轮 `amd/model.py` 的哈希在仓库全部提交中都不存在，`unquantized_fused_moe_method.py`、
`logits_processor.py` 也是整改前版本。即**真机运行的软件栈无法从任何 commit 复现**，它的启动链、
MoE 接线、HC 调用点都不是 HEAD 的内容。此前 30 层门禁只校验"仓库源码 vs CPU 桩"，从不校验
"安装态 vs 仓库 HEAD"，因此这条漂移从未被拦截。

永久门禁：`tools/audit/install_identity.py`（逐个生产文件比对 site-packages 实算 sha256 与 HEAD blob，
DRIFT/MISSING 即 exit 2）。当前实测 `INSTALL_IDENTITY: OK (15 files, 0 drift)`。

### 2. HC 融合为何在真机未加载

CPU 容器内实测（`tools/audit/hc_probe.py`，Slurm 1409354，DCU=0）：

- 安装态 `hc_fused.hc_decode_fused` **不是 None**；
- `_load()` 成功，来源 `INSTALLED`（`amd/lib/libq4hc_gemv.so`），无 note_fail；
- 候选路径 `REPO` 在真机同构 NFS 下也存在。

即"库加载能力"本身没问题。真机 maps 里没有 `libq4hc_gemv.so`，只可能是当时那份
（不可复现的）`model.py` 根本没有走到 `GatedResidual.mix()` 的融合分支或未导入 `hc_fused`；
一份在仓库里不存在的文件无法进一步归因，故本项定性为：**真机跑的不是 HEAD 的 HC 接线**。
下一轮已在三个层面留证据：`Q4_HC_BOOT_CHECK` 启动即打印 `hc_status()`（含 import_error、
Q4_HC_FUSED、lib_state）；`mix()` 内 `_HC_TRACE` 计数 `calls/fused_ok/fused_none/module_none`；
`hc_fused` 每个早退分支写 `note_fail(具体原因)`，不再静默返回 None。

### 3. 30 项台账口径

`tools/audit/ledger_count.py` 只认主表 30 行并按编号去重：**✅18 / 🔄7 / 📅5**（此前 grep 的
✅32/🔄10/📅6 是主表+证据表重复计数）。剩余 12 项（5、6、16、17、18、20、21、22、23、24、25、28）
均为 P2/P3 研究项或需真机校准者，不阻断本轮安装态验收。

## 2026-12-12 第二轮真机验收（已授权，已取证，进程已清理）

### 通过项（实测证据）

| # | 项目 | 结果 |
| --- | --- | --- |
| 1 | 安装态唯一性 | `install_identity`: **24 文件（16py+8so）0 drift**，manifest head=cb39beb |
| 2 | ABI 预检+严格导入 | A0–A4 全 PASS，`STRICT_IMPORT_OK`，`START_CHECK_OK` |
| 3 | 服务 | HEALTH 200；架构 Qwen4ExpForConditionalGeneration；V1 0.32.0；TP2 BF16；双卡 BW |
| 4 | 8-token | HTTP 200，热态 ttfb=8.367s（冷态首请求含 profile 38.6s）；响应"古都之一，北京城的中轴线是" |
| 5 | 稳态 decode | **流式逐 token：127 tokens / 100.5s，TTFB 1.005s，中位间隔 0.781s → 稳态 1.281 tok/s**；非流式端到端 1.27 tok/s；1.19 为旧栈端到端口径（不重复使用） |
| 6 | 算子真实加载 | **TP0/TP1 双 rank maps 均含** `libq4gdncs.so` + `libq4gemv_bf16_nt.so` + `libq4moe_bf16.so`（INSTALLED 路径）。对比上一轮 libq4 全无、6 热点全落 reference.torch：生产接线生效 |

### 本轮真机新发现并已修（CPU 提交）

| 缺陷 | 归因 | 修复 commit |
| --- | --- | --- |
| `python -m vllm` 报 No module named vllm.__main__ | venv 无 __main__.py 且 bin/vllm shebang 指向构建机 | `4adaf9a`：入口改 `vllm.entrypoints.cli.main` 并纳入严格导入 |
| `_C::weak_ref_tensor` 重复注册 rc=134 abort | 注册顺序：py 层 FRAGMENT 定义先于 C++ TORCH_LIBRARY | `4adaf9a`：先 import vllm_fl._C 再走 FRAGMENT |
| boot check 无日志（3 层原因） | ① model.py 缺 logger 定义（NameError 被 except 吞）② vLLM 0.32 对第三方子 logger INFO 不输出（真机实测 LOGTEST 0 输出）③ 改 print 后 worker stdout 被 vllm 日志管道接管仍不可见 | ①`ba4da03` 补 logger；②③`cf75d47` 改 print——**print 仍不可见，剩余缺陷回 CPU 修**（方向：诊断写固定文件 + vllm warning 通道双写） |
| install_overlay 不清 __pycache__ | NFS mtime 语义下旧 pyc 遮蔽新 .py | `ba4da03` 覆盖后清对应 pyc |

### 真机性能口径

- NFS 权重加载：33 片 5:26–8:22（冷读 41s/片 → 预热后 8s/片）；日志明示 105.84GiB > 90% RAM，vLLM 自动跳过内存预取
- 稳态 decode 1.281 tok/s = enforce-eager 下的实测值，与上一轮 1.19 端到端口径的差来自 TTFB 计入方式，非性能倒退

### 遗留（全部 CPU 可修，不阻断安装态验收）

1. boot check 输出通道：改为诊断文件 + vllm warning 双写（下一轮真机验证）
2. hc_mix 融合路径：本轮 libq4hc_gemv.so 仍未进 maps（与 boot check 输出同源问题——无法在真机日志确认调用计数），回 CPU 用诊断文件方案重验
3. 17 项准入更新：P0.1/P0.2/C03 已具备真机数据，A03/P0.2b/P0.5/B01/P0.4 仍 BLOCKED-HW

证据目录：真机 `/root/q4ev/r3/`（稳态+8token+首轮 maps）、`/root/q4ev/r5/`（终轮 maps+8token+serve 日志）。


---

## 收口轮：数学优化成果生产接线（CPU 完成，tag gfx936-acceptance-v2）

### 本轮接入项

| 成果 | 生产接线 | 状态 |
|---|---|---|
| R01 Dispatcher | 新增运行时决策出口 `switch_enabled(op)` / `runtime_allowed(op, num_tokens, dtype)`；moe/gemv/gdn/hc 四模块开关统一改调 Dispatcher，消除各模块重复 getenv | WIRED，CPU 真实调用测试通过 |
| R03 Graph | `prod_config.graph` 段（默认 OFF、gate_env=VLLM_FL_HYGON_GRAPH、note 注明真机 capture 验收前禁止默认开）；`prod_config.graph_gate_env(cfg)` 派生；`start_hygon.sh` 启动时导出门控环境变量 | WIRED（配置侧）；capture 本体在上游 vllm_fl/platform 包，实测 BLOCKED-HW |
| R10/R02 Optuna | 启动参数派生链已通（ARGS=TP2/8192/0.92/bf16/enforce-eager；perf_budget 配置保留；MTP 阈值决策 `mtp_pick_threshold` 保留，当前 speculative_config=None 未启用 MTP） | WIRED，配置消费测试通过 |
| R04 HC 融合 | 未进 maps；CPU 静态候选断点：①`xn.is_cuda` 在 DTK HCU 张量返回值未实测；②维度守卫 K==w_down.shape[1]（K=hidden 2048，down 输入维 hyper_hidden_size=8192）。CPU 阶段不盲改内核，下一轮按 hc_trace last_reason 定案 | BLOCKED-HW |

### 验证与冻结

- 全量 `tests/install`：**34 passed**；install 层门禁 `GQ_GATE_OK: True`
- 安装态身份：24 文件 0 drift（manifest 对齐代码冻结点 baf056d）
- 冻结 tag：`gfx936-acceptance-v2`（HEAD 76ce8dd）
- 本轮全程 GPU/DCU=0，未连真机；未新增门禁、未新增监控、未重复建模
