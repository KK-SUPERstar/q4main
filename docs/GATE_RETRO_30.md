# 30 层质量门禁复盘：本轮真机缺陷逐项归因（2026-12-12）

> 结论先行：30 层门禁**全部 PASS 却漏掉 7 类真机缺陷**，根因不是"某层没跑"，而是
> **门禁验证对象是"仓库源码 + CPU 模拟"，不是"安装态 + 真实动态链接"**。
> 本轮把门禁对象整体前移到安装态，并为每类缺陷补了永久回归测试。

## 一、缺陷 → 遗漏门禁 → 永久回归

| # | 真机缺陷（证据） | 哪层门禁该拦而没拦 | 为什么没拦住 | 永久回归（本轮新增） |
|---|---|---|---|---|
| D1 | `vllm_fl._C` 三重阻塞：缺 `libglog.so.1`、缺 `GLIBCXX_3.4.32`、`libtorch*` RUNPATH 指向构建机绝对路径（`13_native_imports.txt` / `14_abi_deps.txt`） | **A04 ABI**、**A06 Link/Load** | A04 只对 4 个自研 `.so` 做 `nm` 符号存在性检查，从不 `ldd` 原生扩展，也不校验 `DT_NEEDED` 能否解析；A06 只验 HSACO/SO 产出，不验"能否 dlopen" | `tests/install/test_abi_preflight.py`（A1/A2/A3/A4 四组）+ `tools/audit/abi_preflight.py`（启动脚本强制）+ `acceptance/slurm/abi_load_probe2.sbatch`（冻结容器内 7 模块导入 + 抽掉 glog 的对照） |
| D2 | `libq4moe_bf16.so` 从未出现在 TP0/TP1 maps（`02_maps_libq4_before.txt` / `07_maps_libq4_after.txt`） | **B07 Dispatch（生产路径）**、**GQ06 wiring** | 两者都只检查"标记字符串是否存在"。`Q4_MOE_FUSED_DISPATCH` 在 `forward_native` 里存在，但 Qwen4 走 `apply_monolithic`，该分支**永不求值**——字符串匹配无法区分"接线"与"死接线" | `tools/audit/install_state.py` 改为**组件→调用串**双检（`moe_monolithic_attempt(` 真实调用）+ `tests/install/test_monolithic.py`（守卫/差分）+ `chain_matrix.py` L3 用真实调用点 |
| D3 | 6 个热点算子全部命中 `reference.torch`（`08_op_dispatch_hits.txt`），回退无告警 | **B07 Dispatch**、**D01 Fault** | 门禁只要求"回退有 reason 字段"，没要求"生产模式下回退即 FAIL"；Fault 注入只测异常路径，不测"该走自研却走了参考" | `native_probe.py` 四级诊断（NOT_PRESENT/MISSING_DEP/ABI_MISMATCH/SILENT_SWALLOW）+ `moe_shared_stats.last_reason` 强制记录 + `chain_matrix` L5 把 FALLBACK 显式标出（不再当 PASS） |
| D4 | `shared_experts is None` 守卫恒假（Qwen4 每层都带共享专家） | **B03 Tensor/Contract**、**GQ18 mutation** | 契约测试只验形状/dtype，不验"守卫条件在真实配置下是否可满足"；mutation 只做代码变异，不做**条件可满足性**变异 | `test_monolithic.py::test_mono_guard_accept`（真实配置必须被接受）+ `test_mono_shared_always_contributes`（共享专家必须贡献，移除即失败） |
| D5 | 生产代码从研发仓库 `release/lib_gfx936` 取 `.so`，安装态 `site-packages` 内**没有任何自研库** | **A07 Deployment**、**A08 Integrity** | A07 只验"能离线重建"，A08 只做 `deployment_drift_audit`（比 `.py` 哈希）；**overlay 比对面里根本没有 `.so`** | `tools/install_overlay.py` 增加 `.so` 安装 + MANIFEST 记录；`_libresolve.py` 把 INSTALLED 置于 REPO 之前；`test_abi_preflight.py::test_prod_config_libs_exist_and_hash` 校验安装态哈希 |
| D6 | NFSv3 元数据延迟（507 文件冷态 stat 19.4s、`import torch` 37s vs 本地 4s）导致启动不可用 | **A03 Environment** | A03 只验 DTK/hipcc/Apptainer 存在，没有任何 I/O 延迟预算 | 见 `docs/REAL_MACHINE_RUNBOOK.md` 新增"启动前冷热态探测"步骤；证据目录固定落 NFS（`EVIDENCE_20261212`），运行期缓存只允许落在可重建的 local-stage |
| D7 | 1.19 tok/s 被当成 decode 性能引用 | **D04 Performance** | D04 只锚定 Roofline 理论值，未规定"端到端速率 ≠ 稳态 decode"的口径 | `release/prod_config/qwen4_bw_bf16_tp2.json` 增加 `acceptance_gate.not_steady_decode`，并在报告中统一口径 |

## 二、结构性问题（比单个缺陷更重要）

1. **门禁验证对象错位**：A/B/C/D 四类共 30 层，绝大多数跑在"仓库源码 + CPU 桩"，而真机跑的是"安装态 site-packages + 容器 + 动态库"。两者之间的差集（`.so` 是否安装、`DT_NEEDED` 是否解析、接线分支是否可达）正好是全部 D1/D2/D5 的藏身处。
2. **字符串匹配冒充接线验证**：`marker in file` 无法证明该分支会被执行。已改为"标记 + 真实调用串 + 守卫可满足性"三重判据。
3. **回退被当作正常路径**：优化器大量 `try/except -> fallback`，但没有任何门禁要求"生产模式回退必须导致 FAIL 或至少显式告警"。

## 三、本轮已落地的门禁变更

| 变更 | 位置 | 效果 |
|---|---|---|
| 新增 ABI 预检（A1–A4） | `tools/audit/abi_preflight.py` | `ldd` 无 `not found` 才允许启动；冻结件 SHA256 固定 |
| 启动脚本强制预检 | `ops/launch/start_hygon.sh` | 预检失败 `exit 3`，**禁止静默回退** |
| 安装态纳入 `.so` | `tools/install_overlay.py` | overlay 15 个 `.py` + 8 个 `.so` 一起安装并记 MANIFEST |
| 库解析唯一入口 | `amd/ops/_libresolve.py` | INSTALLED 优先，来源可取证（`native_lib_resolution()`） |
| 接线判据升级 | `tools/audit/install_state.py` | 组件→标记→调用串三查，死代码数必须为 0 |
| 六级矩阵全量 | `tools/audit/op_registry.py` + `chain_matrix.py` | 13 条台账（4 ACTIVE 内核 / 1 UNWIRED / 3 SUPERSEDED / 4 Python / 1 ARCH_LEGACY） |
| 门禁自测 | `tests/install`（30 例） | 含"故意破坏必须失败"类用例（伪造 SONAME、哈希不符） |

## 四、仍然存在的门禁边界（不掩盖）

- L5「实际执行」在真机上缺 profiler/计数器证据，当前一律记 `UNKNOWN`，不得写成 PASS。
- `moe_monolithic` 的 `L4` 仍是 `NOT_LOADED`：本轮只完成 CPU 侧接线，未获真机授权。
- D6（NFS 延迟）没有自动化门禁，只有 runbook 步骤；要变成门禁需要真机侧可测指标，属 BLOCKED-HW。
