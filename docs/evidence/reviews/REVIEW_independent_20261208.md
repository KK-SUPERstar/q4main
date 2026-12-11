# Qwen4-35B-A3B / 海光 BW1000 适配项目 独立技术审查报告

- 审查对象：`/root/private_data/qwen4_vllm`（主机 `[REDACTED_INSTANCE]��-25243`，2×BW1000 gfx936，DTK 26.04，venv310）
- 审查时点：2026-12-08 14:30–14:47（CST），审查窗口内有一次在跑的完整模型启动（run38）被完整观测到结局
- 审查性质：**严格只读**。未改动任何源码/配置/Git/系统环境，未安装依赖，未启动或停止服务，未跑 GPU 任务；仅执行 `ls / cat / grep / git log / git show / git diff / md5sum / readelf / ps / hy-smi` 等只读命令
- 证据口径：本报告所有结论只引用源码行号、原始日志行号、Git 对象、文件元数据与进程状态。开发方文档（HANDOVER.md / REVIEW*.md）**只作为「被审查的主张」**，不作为证据

---

## A. 执行摘要

本轮有真实可验证的进展，但核心目标未达成。真实进展三项：`flaggems_vllm` shim 补齐 `flash_mla` 后，FlagGems 注册在**真实服务**中不再是 11 op/11 reference，而是 12 op/24 impl，且 5 个 MoE 算子日志确认 `using 'default.flagos'`；自研 decode MoE kernel 在真实服务中命中 5760 次、`error=0`；GPU 互斥与台架工具链成型。

但本轮的 P2 最高优先级目标「定位每层 MoE 差额」**没有达成**：所谓新结论「差额 2.5 ms、瓶颈是 CPU dispatch」建立在两组不可比数据上——台架每专家中间维 `I=512`（真实模型 `I=256`），且新插桩 `prof_moe_v2` 虽已装入安装态却**零产出**（`logs/prof_moe_v2_*.jsonl` 不存在）。审查窗口内 run38 的 CUDA graph 实验以两个 worker 原生崩溃（各 4.1 GB core）告终，端到端性能无任何可采信新数据。

---

## B. Git 及运行状态

### B.1 Git

| 项 | 值 | 证据 |
|---|---|---|
| HEAD | `390c6352382f7d2fb9d03118231afb99e70bfd27` | `git rev-parse HEAD` |
| 分支 | `master` | `git branch -vv` |
| 提交总数 | 35 | `git rev-list --count HEAD` |
| 最近提交 | `390c635 tools(P0/P1): dispatch hit verification + full-chain bench fixes` → `ceaeb6e fix(flaggems): shim was missing flash_mla` | `git log --oneline -15` |

**工作树未提交项（12）**，其中 3 个是被覆盖的原始数据、9 个是未入库的新代码/脚本：

```
 M .gitignore
 M prof_moe_breakdown_r0.txt      ← 模型内 MoE 分段原始数据被覆盖
 M prof_sections_r0.txt           ← 模型内层分段原始数据被覆盖（diff 166 行）
?? REVIEW_TAKEOVER.md  ?? measure_prof.sh  ?? patch_weakref.py
?? patches/_C_ops_registry.py.orig_before_hygon_weakref
?? patches/prof_moe_v2.py
?? run35.sh  ?? run36_prof.sh  ?? run37.sh  ?? run38.sh
?? tools/.serve35_cmd.sh  ?? tools/.serve36_prof_cmd.sh
?? tools/.serve37_graph_cmd.sh  ?? tools/.serve38_cudagraph_cmd.sh
?? tools/analyze_trace.py  ?? tools/moe_prof_chain.py
```

含义：本轮最关键的 P2 插桩（`patches/prof_moe_v2.py`）、绕开 `vllm_fl._C` 的 `patch_weakref.py`、以及全部 run35–38 实验脚本**都未提交**；同时两份模型内原始测量文件被新值**同名覆盖**（旧值仅存于 git，见 B.3）。

### B.2 服务与硬件（审查时点 14:46:30）

| 项 | 值 | 证据 |
|---|---|---|
| 当前任务 | `serve_cudagraph`（run38），14:41:14 取锁启动 | `logs/gpu_lock.log:379-381`、`.gpu.lock` |
| 结局 | **worker 原生崩溃**，两个 core 文件生成于 14:46 | `core.237862`、`core.237863`（各约 4.13 GB） |
| 残留进程 | 主进程 237436（`Sl`）、EngineCore 237643（`Rl`）仍在，Worker 已退出 | `ps -o pid,stat` |
| 退出码 | `logs/last_exit_code` = `1`；gpu_lock 未写入 `DONE` 记录 | 同上 |
| DCU | HCU0 85 W / HCU1 839 W，两卡 VRAM 84%，HCU% 0 | `hy-smi` |

`gpu_lock.sh` 记录与服务实际退出不同步：14:24 那次 `serve_graph` 与本次 `serve_cudagraph` 都**没有 DONE 行**，锁靠进程消亡释放。这不影响互斥本身（flock 语义正确），但「上次任务退出码」信息会失真（本次显示「上次任务退出码: 1」实际来自 `last_exit_code` 文件而非 DONE 记录）。

### B.3 原始数据版本关系（关键）

| 文件 | 当前工作树（13:08） | git HEAD 版本 | 差异 |
|---|---|---|---|
| `prof_moe_breakdown_r0.txt` | `moe.experts 4.688 ms/call`（100 calls）、`moe.total 4.7104` | `moe.experts 8.0512`（100 calls）、`moe.total 8.0600` | 2 倍级差异，文件名未变 |
| `prof_sections_r0.txt` | mlp 5.777 / linear_attn 5.925 / indexed_attn 6.949 ms/call | 旧版（git 可取） | 166 行改动 |

结论：**同一路径的原始测量文件被新数据覆盖**，任何「之前是多少、现在是多少」的对比都必须显式声明取的是 git 版本还是工作树版本，否则极易产生本报告 D 节第 4 条那类错误。

---

## C. 已证实的新成果

以下每项均在审查窗口内由独立命令或原始日志确认，不依赖开发方自述。

### C.1 FlagGems 注册修复在**真实服务**中生效（本轮最实质成果，部分覆盖）

| 证据 | 内容 |
|---|---|
| `logs/serve_run35d_125338.log:1651` | `FlagGems-vllm integration activated: package=…/site-packages/flaggems_vllm.py` |
| `:1654` | `OpManager initialized: 12 ops with 24 implementations` |
| `:1656-1668` | `Op 'silu_and_mul' / 'topk_softmax' / 'moe_align_block_size' / 'invoke_fused_moe_triton_kernel' / 'moe_sum' using 'default.flagos'`（5 个算子，双 rank 各一行） |
| `logs/serve_cudagraph_20261208-144114.log:1674, 14:45:21-22` | run38 同样完成 12 op/24 impl 注册，同一 5 个算子 `using 'default.flagos'` |

对照修复前：`docs/flagos_mapping.md:28/167` 引用的旧日志为 `OpManager initialized: 11 ops with 11 implementations` + `Failed to register FlagGems operators: No module named 'flaggems_vllm'`。因此「缺 companion 包导致整批注册中止」这一根因判断**成立**，并已在真实服务上被修复。

**但只到「注册 + 解析」层**：12 个注册算子里只有 5 个在服务日志留下 `using` 行；`rms_norm`、`rotary_embedding`、`attention_backend`、`grouped_topk`、`gelu_and_mul`、`dynamic_per_token_quant_int8`、`w8a8_moe_experts` 在真实服务中**无命中记录**（全库 `grep "Op '.*' using" logs/serve*.log` 只返回上述 5 名）。三个验收层次（注册 / 真实执行 / 数值正确 / 模型集成）必须分开，见 D.3。

### C.2 shim 与安装态一致性可核对

```
62f7383006b92744db14d64a8f0ced50  patches/flaggems_vllm.py
62f7383006b92744db14d64a8f0ced50  venv310/lib/python3.10/site-packages/flaggems_vllm.py
```

仓库副本与安装态字节一致（md5 `62f73830`）。**注意**：`HANDOVER.md:193` 写的是 `3e095b2a`，与实测不符（见 P2-1）。

### C.3 自研 decode MoE kernel 在真实服务中高命中、零报错

`logs/fast_moe_stats_r0.txt` / `r1.txt`（r0 与 r1 内容一致）：

```
hit 5760   hit_triton 5760   hit_torch 0
fallback_cond 201   error 0   tokens_hit 5920   bad_id_slots 0
```

- 命中的 5760 次全部走 Triton kernel，torch 回退路径 0 次
- `error=0`：`try_decode` 内部异常路径（`qwen4_moe_decode.py:329-346`）从未触发
- `fallback_cond=201`：静态门禁拒绝（约占总尝试 3.4%），属设计内回退，非错误
- 门禁实现与文档一致：`qwen4_moe_decode.py:235-246`（SiLU 白名单、未量化、T≤`_MAX_TOKENS`、连续性/stride、shape 契约、`apply_router_weight_on_input=False`、LoRA 上下文），`_shape_ok` 在 `:181-213` 覆盖 `w1/w2/x/topk_weights/topk_ids/output` 全套契约与 `2*I` 布局

kernel 的越界语义也在源码层可核（`qwen4_moe_triton.py:29-30, 53` 与 `:71-75`）：非法 id 用 `tl.where(valid, …, 0)` 置零贡献，不做回绕映射，与文档一致。

**未覆盖/统计不自洽**：`hit+tokens_hit` 与 `fallback_cond` 无法闭合（5760+201=5961 ≠ 5920，`tokens_hit` 又大于 `hit`），说明存在 `T>1` 批量调用与回退混计，计数口径未文档化（P2-3）。

### C.4 台架侧的单算子数值与通信基线

| 项 | 值 | 证据 |
|---|---|---|
| 台架 dispatch 全量解析 | 12/12 `selected=default.flagos`，`all ops off reference.torch: True` | `logs/dispatch_verify_r0_20261208-113104.txt` |
| topk_softmax 数值 | `max_abs=1.490e-08`，`ids_match=True` | 同上 |
| TP2 RCCL SUM `[1,2048]` fp16 | p50 `0.09856 ms`，p99 `0.12867 ms`（200 iter） | `logs/bench_rccl_r0_20261208-083500.json` |

这是「单算子数值 + dispatch 解析」证据，**不是**模型集成证据。

### C.5 工程面：GPU 互斥与台架工具成立

- `tools/gpu_guard.sh` + `tools/gpu_guard.py` 的 flock 语义在窗口内被观测到有效（14:41 任务「立即拿到锁」，说明前一轮已释放）
- 台架 `tools/moe_chain_bench.py` 已修掉三处硬缺陷（`moe_chain_bench.py:3-15` 注释与其代码一致）：预热/测量分离、嵌套区间不双计、TP2 分片与 AllReduce 返回值语义

---

## D. 不成立或证据不足的结论

### D.1 「约 6.4 ms 差额」——不成立，依据的两个数都已失效

| 原始主张 | 审查结论 | 依据 |
|---|---|---|
| 模型内 `moe.experts` ≈ 8.05 ms/层 | 是 **FlagGems 修复前**的旧数据；当前同路径文件为 4.688 ms | `git show HEAD:prof_moe_breakdown_r0.txt` → `8.0512`；工作树 → `4.6880` |
| 独立 MoERunner 台架 ≈ 1.65 ms | 数据存在，但来自 11:46/11:48 的**旧版台架**，与 13:43 版不同次、不同版本 | `logs/bench_moe_chain_r0_20261208-114647.txt:25`「this bench runner.forward device=1.6301 host=1.6568 ms」；13:43 版为 `2.1960` |
| 差额 6.4 ms | 两个数不同版本、不同口径相减，**不成立** | 同上 |

注：`REVIEW_TAKEOVER.md:12` 称「1.65 ms 无出处」，此说法本身不准确——它确实存在于 11:46/11:48 两份台架日志里。

### D.2 「差额 2.5 ms、瓶颈是 CPU dispatch」——方向可能对，但**未被可靠定位**

这是本轮最需要审慎对待的结论。采信链条上有三处硬缺口：

1. **形状不一致（决定性）**：台架 JSON 记录 `shapes: {"I_full": 512, "I_per_rank": 512, "Is": 256}`（`logs/bench_moe_chain_r0_20261208-134333.json`），而真实模型分片后每专家中间维为 **256**：`w1_shape=(256, 512, 2048)` → `2I=512` → `I=256`（`logs/moe_verify_r0.txt:5-6`）。台架每个专家的 GEMM 规模是真实模型的 **2 倍**，两者 `runner.forward` / `moe.experts` 不具备可比性，相减得到的 2.5 ms 不成立。
2. **新插桩零产出**：`patches/prof_moe_v2.py` 已成功写入安装态（`vllm_fl/ops/fused_moe/layer.py` 与 `vllm/models/qwen4_exp/amd/model.py` 各命中 1 处 `QWEN4_MOE_V2_PROF`），但 `ls logs/prof_moe_v2_*.jsonl` **数量为 0**。即：设计中的 9 段（gate / select_experts / shared / kernel.apply / _prepare / _allocate / experts.apply / _finalize / allreduce）**从未在真实模型上产出过一行数据**。审查指令第四章第 2 点「是否取得真实完整模型、双 Rank、稳态 Decode 的分段数据」的答案是**否**。
3. **现有 CPU 侧证据来自另一个环境**：`logs/prof_moe_chain_r0.txt` 是 TP1、dummy 权重、50 iter 的独立进程 profiler（`tools/moe_prof_chain.py:47-85` 全 stub）。其数据本身自洽：`vllm::moe_forward_shared` self CPU `59.792ms/50 = 1.196 ms/call`，CUDA total `6.362ms/50 = 0.127 ms/call`，`Self CPU total 109.373ms/50 = 2.19 ms/call`，`Self CUDA 6.496ms/50 = 0.130 ms/call`。**但**：该环境下 CPU:GPU ≈ 16.8:1，而 `REVIEW_TAKEOVER.md:28` 写的「CPU/GPU ≈ 8.4x」与其自身数据不符（它把 `self_cuda` 与 `cuda_total` 混用、且 0.26 ms 的分子来源不明）。这不是小算术问题——**引用口径不稳的倍数去支撑「瓶颈是 CPU dispatch」，等于把方法误差当成物理结论**。

补充：插桩自身扰动未量化。`prof_moe_v2` 每个 stage 建 2 个 `cuda.Event` 并 `record()`（`patches/prof_moe_v2.py:93-100`），9 段 × 40 层 ≈ 700+ 次 event/次 decode，且每 300 对做一次全同步（`:145`）。在 run38 观测到 TP0/TP1 各 ~790% CPU 的机器上，这些开销会同时抬高 host 与 device 区间。**没有同一次运行的「插桩关/开」对照**，模型内 4.688 ms 的绝对值不可直接采信。

**结论：约 6.4 ms 差额（旧口径）不成立；约 2.5 ms 差额（新口径）未被可靠定位。方向性判断「CPU 侧调度是重要成本」有台架级证据支持，但不足以量化到模型内每层毫秒级。**

### D.3 「12 个算子 `default.flagos` ⇒ 适配完成」——混淆了四个层次

| 层次 | 实际状态 | 证据 |
|---|---|---|
| ① 注册 | 12/12 完成 | `dispatch_verify_r0_113104`、`serve_run35d:1654` |
| ② 真实服务解析/命中 | **5/12** 有 `using` 行 | `serve_run35d:1656-1668` |
| ③ 单算子数值 | **1/12** 有数值证据（topk_softmax 1.49e-08） | `dispatch_verify_r0_113104` |
| ④ 真实模型集成正确性 | **0 项**（无逐 token 对齐的原始数据文件） | `HANDOVER.md:102` 为自述，仓库内未见对应原始产物 |

因此「把 12 算子选到 `default.flagos`」只能证明 ①，不能推出 ②③④。审查指令特别点出的这一项，开发方文档表述是**过度概括**的。

### D.4 「性能提升」——无任何可采信数据，且度量脚本本身有 bug

唯一可复现的端到端产物 `logs/bench_20261208-065924.json`：

```json
{"prompt_tokens": 10, "tokens": 48, "ttft": 1.263, "decode_tps": 2.6159298775797832e-08,
 "e2e_tps": 1.7017, "prefill_tps": 7.92, "wall": 28.207}
```

- `decode_tps = 2.6e-08`：物理上不可能（48 token / 28 s 应为 1.7 量级），**度量字段计算错误**。凡引用该字段的分析（包括任何「decode 提速」结论）都无效（P1-10）
- `e2e_tps = 1.70`：与 `HANDOVER.md:108`「1.58/1.59/1.63 tok/s」不同源、不同次，仓库内未见该组三次重复的原始 JSON
- 与基线 `5.19 tok/s` 不可比：基线为 Transformers + 贪心 24 token（`/root/private_data/qwen4/BASELINE.md`），vLLM 侧为 48 token + 不同采样与并发条件

**结论：本轮不得宣称任何性能提升；也无证据表明比修复前变快。**

### D.5 开发方文档与实测冲突（逐条）

| 文档主张 | 实测 | 影响 |
|---|---|---|
| `HANDOVER.md:149` 只有 2 个 core（06:43、06:51） | 实际 **5 个**：`core.197945`(11:31, 2.05 GB)、`core.237862`/`core.237863`(14:46, 各 4.13 GB) + 原 2 个 | 崩溃事件被漏记两次（P1-6、P1-5） |
| `HANDOVER.md:193` shim md5 `3e095b2a` | `62f73830` | 交接核对命令会误报不一致（P2-1） |
| `HANDOVER.md:95` `hit=7565, error=0` | 当前 `hit=5760, fallback=201` | 不同次运行，未标注版本（P2-3） |
| `HANDOVER.md:5` 「研发暂停，GPU 已释放，无 vLLM 进程」 | 交接后又跑了 run35b–d、run36–38，窗口内服务在运行 | 状态描述已过期 |
| `docs/flagos_mapping.md:16` 「E=128、moe_inter=2048」 | `model_qwen4_exp/config.json`：`num_experts: 256`、`moe_intermediate_size: 512`、`shared_expert_intermediate_size: 512` | 登记表环境基线事实错误，其列出的形状类结论需重核（P1-11） |
| `REVIEW_TAKEOVER.md:12` 「1.65 ms 无出处」 | 存在于 11:46/11:48 台架日志 | 推翻前任时用错了依据 |
| `REVIEW_TAKEOVER.md:28` 「CPU/GPU ≈ 8.4x」 | 同文件数据 2.14/0.26；profiler 实测 self CPU 2.19 / self CUDA 0.13（≈16.8） | 倍数不可用于定论 |

---

## E. P2 性能归因（本轮最高优先级）

### E.1 最新实测（仅列可信部分）

| 观测 | 值 | 计时边界 | 可信度 |
|---|---|---|---|
| 模型内 `moe.experts` | 4.688 ms/call（100 calls） | `cuda.Event` 对，模型内插桩开启；TP2 真实服务 | 中：绝对值受插桩扰动，且无同轮关插桩对照 |
| 模型内 `moe.total` | 4.7104 ms/call | 同上（含 shared+add+view） | 中 |
| 模型内 `moe.shared` | 0.0224 ms/call | 同上 | 中 |
| 台架 `runner.forward` | 2.1960 device / 2.1707 host（30 iter, TP2） | StageTimer，一次同步后解析 | 中：形状 `I=512` ≠ 真实 256，**不可与上一行相减** |
| 台架内层合计 | `kernel.apply` 0.8974；其内含 `_prepare` 0.0332 / `_allocate` 0.1235 / `experts.apply` 0.3964 / `_finalize` 0.0281 | 同上 | 中：内层和 1.3467 与 `kernel.apply` 0.8974 **不自洽**（子区间和大于父区间），说明该段仍有重复计时或归属错误 |
| 台架 `moe_decode` | 0.2513 device | 同上 | 中 |
| 台架 `allreduce` | 0.2389 device | 真实 TP2 RCCL | 高（与 RCCL 微基准 0.0986 p50 同量级） |
| profiler（TP1 台架） | self CPU 1.196 ms/call、CUDA total 0.127 ms/call；`_gate_up` 29.1 us、`_down` 40.9 us | 独立进程 torch.profiler | 中：TP1 + dummy 权重，非服务环境 |

### E.2 计时口径问题（会直接改变结论）

1. **父子区间自相矛盾**：`kernel.apply` 0.8974 ms 却包含合计 1.3467 ms 的子段。P1 注释声称「内层和只算内层、不重复计」，但数字说明归属仍未理顺。
2. **台架报告仍在用过期硬编码基线**：`tools/moe_chain_bench.py:53-55` 写死 `MODEL_TOTAL_MS = 8.06`、`MODEL_EXPERTS_BAND_MS = (7.06, 8.22)`（均取自已被覆盖的旧版数据）。13:43 的报告因此输出「`gap vs model band midpoint 7.64 ms: -5.2690 ms`」——**这是用废数据算出的伪结论**，却会被下游读成「台架远快于模型」（P1-3）。
3. **同一文件内自相矛盾**：13:43 txt 的表格写 `runner.forward device=2.1960`，其 `## comparisons` 段却写「`runner.forward device=2.3710`」。
4. **Host / Device 混用风险**：`prof_moe_chain_r0.txt` 证明存在大量 CPU 侧镜像操作（`hipEventRecord 900 次/50 iter`、`hipLaunchKernel`、`aten::linear` 等），任何把 host wall 当 kernel 时间或反之的读数都会放大误差——开发方自述里已出现过一次（0.27 ms host 被当 kernel）。
5. **RCCL 是否在区间内**：`bench_rccl` 用「集合通信返回后记录 event」（`patches/prof_moe_v2.py:13` 注释意图），但服务内 `disable_custom_all_reduce=True`、`flashinfer AllReduce 不可用`（`docs/flagos_mapping.md:48`、日志 `:91`），实际走 RCCL；台架 `allreduce 0.2389 ms` 与 RCCL p50 0.0986 ms 差 2.4 倍，说明台架该段包含 Python 胶水与同步，不能当纯通信时间。

### E.3 审查指令第四章 7 问的逐条答复

| # | 问题 | 答 | 依据 |
|---|---|---|---|
| 1 | 最新插桩是否真正安装到运行中 MoERunner | **代码已装，运行零产出** | MARK 各 1 处；`logs/prof_moe_v2_*.jsonl` 计数 0 |
| 2 | 是否取得真实完整模型、双 Rank、稳态 Decode 分段数据 | **否** | 同上；现有模型内数据只有 3 段（shared/experts/total） |
| 3 | 两套测量是否同计算范围/形状/Rank/精度/计时口径 | **否**（形状 I 512 vs 256；TP1 vs TP2；dummy vs 真权重；插桩开 vs 关） | 见 D.2、E.1 |
| 4 | 是否重复计时/嵌套相加/异步事件错误/错流计时 | **存在**（父区间小于子区间和；报告混入旧基线；同文件两处 device 值不一） | 见 E.2 第 1–3 条 |
| 5 | 是否区分 Host Wall / Device Event / CPU 等待 / RCCL | 部分：台架有双轨字段，但报告层未强制区分，且 allreduce 段混入胶水 | `bench_moe_chain_r0_134333.txt` 表头 vs `comparisons` |
| 6 | 是否有代码证明自研 kernel 命中后不重复执行 stock experts | **是（静态可证）** | `patches/apply_decode_fast.py:7-17` 在 `TritonExpertsFL.apply` 开头 `return`；`qwen4_moe_decode.py:298` 命中即 `return True`；服务统计 `hit_triton=5760, hit_torch=0` |
| 7 | 是否存在未知同步/D2H/重复算子/异常 launch 开销 | **未确认**：台架计数 `explicit_syncs 0 / d2h_items 0` 只是插桩覆盖范围的声明，不等于全局无同步；模型内无同类计数 | `bench_moe_chain_r0_134333.txt` |

### E.4 明确回答

> **约 6.4 ms 差额是否已被可靠定位？**
> **没有。** 旧口径（8.05 vs 1.65）本身不成立；新口径（4.688 vs 2.196 → 2.5 ms）的两个数分属不可比形状/环境，且模型内新插桩零产出、无插桩关/开对照。当前「CPU dispatch 主导」只能算**方向性假设**，不具备毫秒级归因资格。

**缺失的关键证据（最小集）**：
1. 真实模型 TP2 稳态 decode 下，MoE 链路的 9 段 host/device 双轨数据（v2 插桩已就位，只差一次运行把 jsonl 落盘）
2. 同一模型服务「插桩关」的对照值（用于扣除插桩自身开销）
3. 台架与真实形状一致（`I=256`）后的 `runner.forward` 重测

**最小补充实验（不需新增 kernel、不需第二次重启即可先做前两步）**：
- 先用**已有**的 `logs/prof_torch/…async_llm.pt.trace.json.gz`（637 KB，14:02，服务进程内产生）离线做 kernel 总和 vs iteration wall 对照：`tools/analyze_trace.py` 已具备读 trace 能力，此步**零 GPU 成本**，可立即回答「模型内一层 MoE 的真实 GPU busy 时间是多少」
- 再用 v2 插桩在**一次**完整模型运行内取一次 9 段 jsonl（同时打开 `QWEN4_MOE_PROF=0` 作对照）
- 台架侧：把 `I_per_rank` 改为 256 重跑 `moe_chain_bench.py`，并删除 `MODEL_TOTAL_MS` 硬编码改为读当前文件

---

## F. 真实端到端性能

| 指标 | 数值 | 口径 | 证据 |
|---|---|---|---|
| 单请求 e2e | **1.70 tok/s** | prompt 10 tok / 生成 48 tok / 贪心、单并发、`--enforce-eager` | `logs/bench_20261208-065924.json` |
| TTFT | 1.20–1.26 s | 同上 | 同上 |
| Prefill | 7.92–8.30 tok/s | 同上 | 同上 |
| decode 段 | **不可用** | `decode_tps` 字段计算错误（2.6e-08） | P1-10 |
| 服务瞬时吞吐 | 1.3–2.0 tok/s | 日志 `Avg generation throughput`，10 s 窗口，非受控基准 | `serve_run35d:1757-1768`、`serve_graph_142412` 尾部 |
| 并发/显存 | KV cache 73,914 tok，并发 36.09× | run35d（eager） | `serve_run35d:1669` |
| TPOT（推算） | ≈573 ms/token | 由 `wall 28.207 s`、`TTFT 1.263 s`、48 token 反算：`(28.207−1.263)/47`；含调度与步进开销，非直接采集 | 同上 |
| 显存 | 52.95 GiB/卡，权重加载 99.95 s | run38 | `serve_cudagraph:14:44:44` |
| 并发吞吐 | **未实测** | 仅有容量上限（见下 KV cache 表），无并发压测产物 | — |
| 当日启动失败次数 | **4 次**（run37×3 + run38×1），另有 3 次成功起服后被终止 | `gpu_lock.log:368-381`；`last_exit_code=1` | — |

与 `5.19 tok/s` 基线对照：**当前不具备可比性**。基线为 Transformers + 24 token 贪心（`BASELINE.md:9`），本轮为 vLLM + 48 token；且 vLLM 侧唯一产物存在度量 bug。可以说的只有一句事实陈述：**本轮没有任何一份可复现数据能证明相对 5.19 tok/s 的提升或退步**。

审查窗口内 run38 的 graph 路线新增一项可量化代价，必须记录：

| 项 | eager（run35d） | graph（run38） | 变化 |
|---|---|---|---|
| KV cache 容量 | 73,914 tokens | **6,516 tokens** | **−91%** |
| 最大并发（2048/req） | 36.09× | **3.18×** | −91% |
| 原因 | — | graph capture 预留 4.0 GiB（`serve_graph_141715.log:1670-1671`：`reserving 4.0 GiB … device budget cap 19.2 GiB`） | — |

即：图捕获路线若成立，也要先解决 KV cache 被挤掉九成的问题，否则「消除 CPU dispatch」换来的是并发能力崩塌。

---

## G. 风险及缺陷

### P0

**本轮未发现 P0 级缺陷**（未发现会导致错误输出且已在生产路径生效的问题）。以下 P1 中 P1-4/P1-5 若继续在生产路径放开，可升级为 P0。

### P1（阻断结论成立 / 有正确性与稳定性风险）

| # | 问题 | 证据定位 | 影响 |
|---|---|---|---|
| P1-1 | 新插桩已装入但零产物，却被用于支撑归因结论 | `patches/prof_moe_v2.py` MARK ×2；`logs/prof_moe_v2_*.jsonl` = 0 | P2 结论无模型内证据 |
| P1-2 | 台架形状与真实模型不一致（`I=512` vs `I=256`） | `bench_moe_chain_r0_134333.json` `shapes`；`moe_verify_r0.txt:5` | 模型内/台架相减无效 |
| P1-3 | 报告输出使用过期硬编码基线 | `tools/moe_chain_bench.py:53-55`；13:43 txt `comparisons` | 产出伪结论「-5.269 ms」 |
| P1-4 | `patch_weakref.py` 用 `torch._C` 私有 API 伪造 weak ref，`borrowed_storage` 不持有 owner | `patch_weakref.py:23-51`；安装态 `vllm_fl/ops/_C_ops_registry.py:83,139` | 生命周期悬垂 → 原生崩溃/数值错误；脚本无自动备份、未入 git |
| P1-5 | CUDA graph 路线在 gfx936 上**原生崩溃复发** | `core.237862`、`core.237863`（14:46, 各 4.13 GB）；日志尾部 ROCR `Runtime::AsyncEventsLoop` 栈 | 每次尝试产生 8 GB core 与 2 次无效重启 |
| P1-6 | `core.197945`（11:31, 2.05 GB, `/usr/bin/python3.10` + `libflash_attention.so`）未被任何文档解释 | `readelf -n` NT_PRPSINFO/NT_FILE；文件时间 11:31 与 `dispatch_verify_*_113104.txt` 同刻 | 存在未声明的崩溃，且与「双 Rank 验证」同批 |
| P1-7 | 注入 hook 静默吞掉一切异常 | `patches/apply_decode_fast.py:8-17` `try/except Exception: pass` | 自研 kernel 失效会无声退回 stock，`error` 计数看不到 |
| P1-8 | 原始测量数据被同名覆盖 | `M prof_sections_r0.txt`（166 行）、`M prof_moe_breakdown_r0.txt` | 版本混淆已实际发生（D.1） |
| P1-9 | bf16 权重写入 fp16 参数的告警多处出现 | run38 日志 14:43:42–14:44:06：`layers.12.linear_attn.conv1d.weight`、`layers.18.mlp.shared_expert.down_proj.weight`、`layers.20.attn_hyper_connection.input_mix_weight_up.weight`、`layers.24.mlp_hyper_connection.hc_norm.weight` | FP16 主线存在未评估的精度路径（conv1d/hc_norm 直接转精度） |
| P1-10 | 端到端度量脚本 `decode_tps` 计算错误 | `bench_20261208-065924.json`（2.6e-08） | 所有吞吐结论失真 |
| P1-11 | FlagOS 登记表环境基线事实错误 | `docs/flagos_mapping.md:16`（E=128/inter=2048）vs `config.json`（256/512） | 该表形状相关结论需重核 |

### P2（工程与可追溯性）

| # | 问题 | 证据 |
|---|---|---|
| P2-1 | `HANDOVER.md:193` shim md5 过期（3e095b2a vs 62f73830），且交接「核对命令」会因文件被覆盖而误导 | C.2 |
| P2-2 | 12 算子中 7 个在真实服务无命中记录 | C.1 |
| P2-3 | `fast_moe_stats` 计数不闭合（5760+201≠5920，tokens_hit>hit） | C.3 |
| P2-4 | 重复实验与产物膨胀：`bench_moe_chain` 7 次（11:41–13:43）、`serve*.log` 49 个、`logs/` 11 GB、5 个 core 共 24 GB | `ls logs/`、`du -sh logs` |
| P2-5 | 12 项关键改动未提交（v2 插桩、weakref patch、run35–38 脚本） | B.1 |
| P2-6 | `REVIEW_TAKEOVER.md` 自身数据矛盾（8.4×、"1.65 无出处"） | D.5 |
| P2-7 | 图捕获预留 4 GiB 使 KV cache −91%，并发 36×→3.18× | F 表 |
| P2-8 | `HANDOVER.md:5` 状态描述已过期（"GPU 已释放/无进程"） | 当前服务在跑 |
| P2-9 | `_prepare/_allocate/experts.apply/_finalize` 子区间和 1.3467 > 父 `kernel.apply` 0.8974 | `bench_moe_chain_r0_134333.txt` |

---

## H. 下一轮最小行动（≤3，按预期收益与证据价值排序）

**H-1（零 GPU 成本，最高优先级）：用已有 trace 把「模型内一层 MoE 到底花多少 GPU 时间」钉死**
`logs/prof_torch/…async_llm.1796709734954079380.pt.trace.json.gz`（637 KB，14:02，服务进程内）已存在，用 `tools/analyze_trace.py` 离线统计 decode 区间内 kernel 总时长、`_gate_up`/`_down`/`aten::mm` 分布、iteration wall 与 kernel 和之差。这一步不启动模型、不占卡，可直接回答 E.4 的三条缺失证据里的第一条。**若 trace 里 kernel 和远小于 iteration wall，CPU dispatch 假设才第一次拥有模型内证据**。

**H-2（一次重启）：让已装好的 v2 插桩真正落盘，并做插桩关/开对照**
`QWEN4_MOE_PROF=1` 起一次，确认 `logs/prof_moe_v2_r{0,1}_*.jsonl` 出现 9 段数据；随后同配置 `QWEN4_MOE_PROF=0` 起一次取对照。验收：`moe.block` 覆盖 ≥90% 的 `moe.experts`，且两轮差值即插桩开销。这一步才使评审能对 4.688 ms 的绝对值下判断。

**H-3（台架，不碰整模型）：把台架形状对齐真实并清掉过期基线**
`I_per_rank` 改 256、`T`/并发与真实 decode 一致（`max_num_seqs=8` → T=1 但保留 K=8）、删除 `tools/moe_chain_bench.py:53-55` 的三处硬编码、修正父子区间归属。验收：`_prepare+_allocate+experts.apply+_finalize ≤ kernel.apply`，且 `runner.forward` 与模型内 `moe.experts` 同形状可比。

> 不建议下一轮继续在整模型上反复试 CUDA graph：`core.237862/237863` 表明当前 weakref 方案在 capture 完成后即崩，应先在**单层 MoE 子图**上验证 capture+replay 的最小可行性，再谈端到端。此项列 H-3 之后，不在本轮三件事内。

---

## I. 独立审查结论

### 结论：**有条件通过**

**理由（不通过的部分）**：
- 本轮唯一最高优先级目标——MoE 每层差额归因——**未达成**。旧「6.4 ms」依据作废；新「2.5 ms」建立在形状不一致（`I=512` vs `256`）与零产出的插桩之上；「CPU dispatch 主导」目前只有 TP1 台架级证据，且其倍数（8.4×）与实测（≈16.8×）不符。
- 端到端性能**无任何可采信新数据**（`decode_tps` 字段错误），不得宣称提升。
- 存在未声明的崩溃（`core.197945` 11:31）与本轮新增崩溃（`core.237862/237863` 14:46），崩溃面在扩大而非收敛。

**通过的部分（构成「有条件」）**：
- `flaggems_vllm` 缺 `flash_mla` 导致整批注册中止这一根因判断正确，且修复在**真实服务**中生效（12 op/24 impl，5 算子 `default.flagos`）。
- 自研 decode MoE kernel 在真实服务中 `hit_triton=5760 / hit_torch=0 / error=0`，注入点与「不重复执行 stock experts」均有源码级证据。
- GPU 互斥、台架工具链、bench 脚本的三处硬缺陷修复，工程质量在提升。

**放行条件（三条，缺一不可）**：
1. 用 H-1（离线 trace）或 H-2（v2 插桩 + 开/关对照）给出**模型内** CPU/GPU 分解，并显式声明插桩开销；
2. 台架形状与真实模型对齐（`I=256`）后重测，删除硬编码基线，修正父子区间归属；
3. 把本轮未提交的 12 项（尤其 `prof_moe_v2.py`、`patch_weakref.py`、run35–38）入库，并为 `_C_ops_registry.py` 建立安装态→仓库可回退映射；同时补齐 `core.197945` 的来源说明。

---

## 附录 1：研发效率与技术判断（对应审查指令第八章 7 问）

| # | 问题 | 答 |
|---|---|---|
| 1 | 相比上轮解决了哪些真实问题 | ① FlagGems 注册中止（缺 `flash_mla`）修复并在服务侧生效；② 台架三处硬缺陷（预热/嵌套双计/TP2 分片）修复；③ 建立 GPU 互斥与 dispatch 验证工具；④ 推翻上轮 8.05 ms 旧值（正确） |
| 2 | 哪些工作未产生有效收益 | ① `prof_moe_v2` 全套插桩（装了、零产出）；② run37 三次启动（2 次参数不当、1 次 weakref 缺 `_C`）；③ run38 全场 graph 尝试（capture 5/5 成功后 worker 崩）；④ 7 次 chain bench 中多数被后续版本取代 |
| 3 | 当前最大瓶颈是否明确 | **未明确**。可确认的只有：GPU kernel 侧自研路径很快（`_gate_up` 29 us、`_down` 41 us），每 token 40 层 × 3 类模块合计约 531 ms（旧 `prof_sections`），与 1.7 tok/s 量级一致；但「513 ms 里各段归属」未定 |
| 4 | 开发方技术判断是否可靠 | **部分可靠，不可全信**。根因定位（缺包/缺符号）与方法修复可靠；两次毫秒级归因（6.4→2.5）都在数据不可比时下结论，且自述文档出现与实测冲突（md5、core 数量、E/I 取值、CPU/GPU 倍数） |
| 5 | 是否继续沿用现有插桩 | **代码可沿用，用法须改**：v2 插桩设计正确（双轨、exclusive 意图、seq 元数据），但必须落盘 + 做开/关对照；同时补「是否覆盖全部 sync/D2H」的全局计数，而非依赖台架声明 |
| 6 | 是否有成熟上游能力可复用 | **有，且未充分利用**：`flag_gems.fused` 的 `top_k_per_row_decode`（indexer 回退目前是逐行 `torch.topk`）、`add_rms_norm`/`fused_add_rms_norm`（norm 未接线）、`chunk_gated_delta_rule`/`FLA`（GDN 仍走第三方 FLA）、`hcu` tuned config（MoE tile 仍走 `get_default_config`）。这些在 `docs/flagos_mapping.md` 已列出，属于本轮的「登记而非执行」 |
| 7 | 下一轮最值得做的一个实验 | **H-1**：离线解析已有 `pt.trace.json.gz`，用零 GPU 成本把模型内 CPU/GPU 分解钉死 |

## 附录 2：关键证据索引

| 用途 | 路径 / 命令 |
|---|---|
| Git 状态 | `git -C /root/private_data/qwen4_vllm log --oneline -15`；`git status --short`；`git diff --stat` |
| 旧值验证 | `git show HEAD:prof_moe_breakdown_r0.txt`（8.0512 ms） |
| 模型结构事实 | `model_qwen4_exp/config.json`（num_experts 256 / moe_inter 512 / 40 层） |
| 真实 TP2 分片 | `logs/moe_verify_r0.txt:5-6`（`w1_shape=(256,512,2048)`） |
| dispatch 真实命中 | `logs/serve_run35d_125338.log:1651,1654,1656-1668`；`logs/serve_cudagraph_20261208-144114.log` 14:45:21-22 |
| dispatch 台架 | `logs/dispatch_verify_r0_20261208-113104.txt`（12 ops/24 impls, PASS） |
| 自研 kernel 命中 | `logs/fast_moe_stats_r0.txt`、`r1.txt` |
| 模型内分段（当前/旧） | 工作树 `prof_moe_breakdown_r0.txt`（4.688）/ `git show HEAD`（8.0512） |
| 台架链路 | `logs/bench_moe_chain_r0_20261208-134333.txt`、`…114647.txt`、对应 `.json` |
| CPU 侧 profiler | `logs/prof_moe_chain_r0.txt`（TP1, 50 iter） |
| RCCL | `logs/bench_rccl_r0_20261208-083500.json` |
| 端到端 | `logs/bench_20261208-065924.json` |
| 基线 | `/root/private_data/qwen4/BASELINE.md`（5.19 tok/s） |
| 崩溃 | `core.197945`(11:31)、`core.237862`/`core.237863`(14:46)、`logs/core/core.154971`(06:43)、`core.155420`(06:51)；`readelf -n` |
| 图捕获失败链 | `logs/serve_graph_20261208-140818.log:1689-1704`（Mamba blocks 23 < max_num_seqs 256）；`…141715.log:1742-1753`（`CUDA graph weak references require the vllm_fl._C extension`）；`…142412.log` 尾部（ROCR 栈） |
| 安装态补丁 | `md5sum` 一致性；`grep -c QWEN4_FAST_MOE_DECODE_HOOK`；`grep _weak_ref_cuda_tensor`；`.orig_*` 目录清单 |

## 附录 3：未验证清单（不臆断）

1. `flag_gems` 是否在运行时暴露 shim `_NAMES` 的全部 20 个名字（无法 import 验证：本机 `import vllm_fl.dispatch` 会挂死；静态 grep 不等于运行期 `getattr` 结果）。间接证据是服务注册无 `Failed to register` 告警 + 5 算子命中。
2. `core.197945` 的具体信号与进程身份（`readelf -n` 只给出 NT_PRPSINFO/NT_FILE，未解码 signal；`gdb` 未安装）。
3. `core.237862/237863` 的崩溃点（日志仅见 ROCR `AsyncEventsLoop` 栈尾，未见 vLLM 侧 Python 栈）。
4. 真实模型与 Transformers 的逐 token 对齐原始数据（`HANDOVER.md:102` 为自述，仓库内未检出对应原始文件）。
5. `logs/prof_torch` 内 trace 的 kernel 级分解（未解析，见 H-1）。
6. 7 个无命中记录算子的实际解析路径（`rms_norm` 走 `native` IR 优先级、OOT 仅挂基类 `RMSNorm` 等推断来自 `docs/flagos_mapping.md`，本轮未独立复核安装态 `layernorm.py` 继承关系）。