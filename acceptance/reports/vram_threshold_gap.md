# 0.95 显存门槛与实际可用显存缺口分析（上机前阻塞项）

- 专项：0.95 显存门槛 vs 实测可用显存缺口（独立监督清单第 14 项，判 0 分）
- 目标环境：Qwen4-35B-A3B，BF16，TP2，海光 gfx936 BW×2，`enforce_eager=True`
- 源码：vLLM 0.32.0 站点包
  `/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/vllm/`
- 复算脚本：`acceptance/vram/recompute.py`（纯 Python，CPU 可跑）；
  机读结果：`acceptance/vram/vram_gap_result.json`
- 配套既有材料：`acceptance/reports/profile_run_budget.md`、`acceptance/reports/memory_audit.md`

> 口径纪律：下文数字分 **解析推算** / **证据复核** / **待真机实测** 三类标注。
> 预算分量沿用 `profile_run_budget.md` 的仿真口径（仿真已验证，真机未核）；
> 本专项**不申请 GPU/DCU、不加载权重、不连真机**，所有真机侧结论须上机后复核。

## 0. 结论摘要

1. **59.67 与 63.98 是同一张卡上的两个不同量**：63.98 GiB 是 `total_memory`
   （标称总量），59.67 GiB 是 `free_memory`（当前空闲）；二者差 4.31 GiB 是
   启动 vLLM 之前已被占用的部分（驱动/ECC/框架常驻预留，证据中无归属任务进程）。
2. **vLLM 的 `gpu_memory_utilization` 乘的是 total_memory，不是 free_memory**
   （`vllm/v1/worker/utils.py:724-725`）；但启动前另有一道硬检查：`free_memory`
   必须 ≥ 按 total 算出的 requested，否则直接 raise
   （`vllm/v1/worker/utils.py:761-765`）。本仓准入门禁与之同构。
3. **判定（口径 A，vLLM 真实规则）**：
   - 预算合计 **48.208 GiB** 本身 **放得下** 实测 free（余量 11.462 GiB），也
     放得下按 total 算的 requested 60.781 GiB（余量 12.573 GiB）；
   - **但过不了准入门禁**：实测 free 59.67 < requested 60.781，
     **每卡缺 1.111 GiB**（G8 证据显示 1.12 GiB，2 位小数展示口径），
     状态 `admission_denied=true`。
4. 缺口本质：0.95 利用率只给非 vLLM 占用留了 `total×(1−0.95)=3.199 GiB` 的
   预留余地，而真机启动前已占 4.31 GiB，**超出预留余地 1.111 GiB**。
5. 若显式以实测 free 为基线，能通过 free 检查的最高利用率为
   `59.67/63.98 = 0.93264`；**这必须是写入基线的显式决策，不允许静默把 0.95
   改成 0.93 凑跑**（见 §6 禁止项）。

## 1. 两个数字的证据复核

### 1.1 63.98 GiB —— total_memory（标称总量）

- 证据文件：`acceptance/evidence/20261211-003534-G1/hardware.json`
  与 `acceptance/evidence/20261211-003534-G1/torch_devices.json`
- 原始字段：`devices[*].vram_gib = 63.98`，`vram_gib_per_card = [63.98, 63.98]`
- 采集来源：`acceptance/g0g9/hw_probe.py:117`
  `vram_gib = round(p.total_memory / 2**30, 2)`，其中
  `p = torch.cuda.get_device_properties(i)`（`hw_probe.py:113-117`）。
- 口径：设备属性上报的**总显存**，2 位小数四舍五入；未舍入的字节值在证据里
  未单独落盘，精确 MiB **待真机确认**。

### 1.2 59.67 GiB —— free_memory（当前空闲）

- 证据文件：`acceptance/evidence/20261211-011300-G8/model.json`
- 原始字段：`admission.cards[*].free_gib = 59.67`，
  `total_gib = 63.98`，`used_gib = 4.31`；
  `admission.required_free_gib = 60.785`；
  `admission.shortages[*].shortfall_gib = 1.12`，`used_gib = 4.31`；
  `admission_denied = true`，`status = "error"`。
- 采集命令（同目录 `cmd.txt`）：
  ```
  .../python3.10 -m acceptance.g0g9.procs.model_probe.py \
    --model .../model_qwen4_exp --repo .../q4main --port 8001 \
    --clean-residue --clean-timeout 90 --out .../20261211-011300-G8/model.json
  ```
- 采集来源：`acceptance/g0g9/gpu_gate.py:218-219`
  ```
  "total_gib": torch.cuda.get_device_properties(i).total_memory / 2**30,
  "free_gib":  torch.cuda.mem_get_info(i)[0] / 2**30
  ```
  free 来自 `mem_get_info` 第 0 项；3 次采样（`SAMPLES=3`）且漂移 ≤0.25 GiB
  才判稳定（`gpu_gate.py:244-259`）。

### 1.3 同量 / 异量判定

**异量**。二者来自同一设备、同一轮探测，但分别是：

| 量 | 取值 | 来源 API | 含义 |
|---|---:|---|---|
| total | 63.98 GiB | `get_device_properties().total_memory` / `mem_get_info[1]` | 卡上标称物理显存总量 |
| free | 59.67 GiB | `mem_get_info[0]` | 探测瞬间可分配空闲量 |
| used | 4.31 GiB | total − free | 探测前已被占用 |

不存在"两次测同一个量得到两个数"的采集误差问题；这是**总量 vs 空闲**的口径差。

### 1.4 4.31 GiB 占用归属（证据复核，归属待真机）

- G8 `admission.procs` 中唯一记录的进程是探针自身（pid 5073，
  `belongs_to_task=false`，`vram_mib=0`）；`cards[*].procs = []`，
  **证据中没有记录到持有显存的外部任务进程**。
- 因此 4.31 GiB 在当前证据下只能归为：驱动/运行时上下文、ECC 预留、框架常驻
  段等**非任务占用**。具体是哪一类、各占多少，证据不足，**待真机**用
  `hy-smi --showmeminfo vram` 与按进程内存列表复核；本专项不现在动任何进程。

## 2. vLLM 源码口径：分母是 total，不是 free

站点包路径：`$Q4SP = /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages`。

1. 内存快照取值（`vllm/utils/mem_utils.py:143`）：
   ```python
   self.free_memory, self.total_memory = torch.accelerator.get_memory_info(device)
   ```
   `total_memory` 是 `get_memory_info` 第 1 项（总量），`free_memory` 是第 0 项。
2. 请求预算计算（`vllm/v1/worker/utils.py:724-725`，`request_memory()`）：
   ```python
   requested_memory = math.ceil(
       init_snapshot.total_memory * cache_config.gpu_memory_utilization
   )
   ```
   **分母明确是 `total_memory`**；`gpu_memory_utilization=0.95` 乘的是总量，
   不是当前空闲。
3. 启动硬检查（`vllm/v1/worker/utils.py:761-765`）：
   ```python
   if init_snapshot.free_memory < requested_memory:
       raise ValueError(...)
   ```
   即：预算按 total 算，但仍要求启动瞬间 free 不低于该预算；不满足就拒绝启动。
4. 调用点（`vllm/v1/worker/gpu_worker.py:534-536`）：分布式初始化、
   `gc.collect()` + `empty_cache()` 之后拍快照，再 `request_memory(...)`。

本仓准入门禁与该规则同构：`acceptance/g0g9/serve_config.py:46-49`
`required_free_gib(total) = round(util × total, 3)`；
`acceptance/g0g9/gpu_gate.py:295` `need = required_free_gib(c.total_gib)`，
再用 `c.free_gib < need` 判缺口。

> 结论：把 0.95 乘到 free 上（口径 B）**不是 vLLM 的行为**，下文仅作对照列出。

## 3. 两口径重算（每卡，GiB；预算分量加总 = 合计，自洽）

预算分量（仿真推算，源自 `profile_run_budget.md`，待真机复核）：

| 分量 | GiB/卡 |
|---|---:|
| weights（BF16，TP2 分片） | 33.074 |
| KV cache（10 层 full-attn，20,480 B/token × 4096 × 128） | 10.000 |
| GDN conv + 递归状态缓存（30 层 linear-attn） | 3.838 |
| 激活 / 临时张量峰值 | 0.388 |
| CUDA/HIP graph 捕获池（eager） | 0.000 |
| Engram / PLE 表（驻显存） | 0.900 |
| 常驻 runner 输入缓冲 | 0.008 |
| **合计** | **48.208** |
| 非 KV 小计 | 38.208 |

### 口径 A —— vLLM 真实规则（util × total；free 须 ≥ requested）

| 项 | 数值 | 说明 / 来源 |
|---|---:|---|
| total | 63.98 | G1 证据（§1.1） |
| free（实测） | 59.67 | G8 证据（§1.2） |
| 启动前已占 | 4.310 | total − free（§1.4） |
| requested = 0.95 × total | **60.781** | `utils.py:724-725`；G8 JSON 记 60.785（未舍入 total 计算，2 位小数展示 60.78） |
| 门禁缺口 = requested − free | **1.111** | G8 展示 1.12；`gpu_gate.py:295-305` |
| 预留余地 = total × (1−0.95) | 3.199 | 0.95 之外允许的非 vLLM 占用 |
| 预留超出 = 已占 − 余地 | 1.111 | 与门禁缺口相等，互为印证 |
| 预算 vs requested 余量 | **12.573** | requested − 48.208 |
| 预算 vs free 余量 | **11.462** | free − 48.208 |
| KV 余地（requested 口径） | 22.573 | requested − 非 KV 38.208 |
| KV 余地（free 口径） | 21.462 | free − 非 KV 38.208 |

### 口径 B —— 假设性 free 分母（**非 vLLM 行为**，仅对照）

| 项 | 数值 | 说明 |
|---|---:|---|
| requested' = 0.95 × free | 56.687 | 假设乘 free；vLLM 不这样算 |
| 预算 vs requested' 余量 | 8.479 | 48.208 ≤ 56.687，放得下 |

### 自洽性校验

- 分量加总：33.074 + 10.000 + 3.838 + 0.388 + 0.000 + 0.900 + 0.008 = **48.208**
  （`recompute.py` 内断言 `components_sum_check=true`）。
- KV：20,480 B/token × 4096 × 128 = 10,737,418,240 B = **10.000 GiB**。
- 缺口两条路径同值：requested − free = 1.111；已占 − 预留余地 = 1.111。

## 4. 判定：48.208 GiB 在当前设备上能不能放下

**分两层回答，避免把两个问题混在一起：**

1. **工作负载本身能否装进实测空闲显存**：**能**。48.208 ≤ 59.67，
   free 口径余量 11.462 GiB；KV 余地 21.462 GiB，当前 KV 10.000 GiB 在其内。
2. **能否通过 vLLM / 本仓准入门禁启动**：**不能**。free 59.67 < requested
   60.781，**每卡缺 1.111 GiB**（G8 实测失败，`admission_denied=true`）。

> 即：模型预算没有算错、也没有超 free；失败点是 0.95 门槛按 total 计算后，
> 真机启动前的非任务占用（4.31 GiB）超过了 0.95 留出的预留余地（3.199 GiB）。
> 这是**设备当前可用状态与门槛口径不匹配**，不是预算 48.208 本身超限。
> 权重真实分片、kernel 工作区等仍属 **待真机复核**，本判定不替代真机 profile。

## 5. 三条可行路径（按风险从低到高排序）

> 前提：三条路都不得用于掩盖脏卡/残留进程；先按 §8 在真机把占用归属查清。

### 路 1 —— 降需求（缩小 KV 占用，扩大负载侧余量）

适用：真机复核后确认非 KV 分量（权重/GDN/激活/Engram）与预算一致，缺口只是
上下文/并发预留偏大。**注意：降需求改变的是负载占用，不会改变门禁启动前采样到
的 free；它不能独立解决 1.111 GiB 的门禁缺口，只能扩大加载后的余量。**

KV 随 `max_model_len × max_num_seqs` 线性增长：

- 每 token 20,480 B；固定 128 并发时每个上下文位置 = 2.5 MiB；
  固定 4096 上下文时每条序列 = 80.0 MiB。
- 要腾出 1.111 GiB（按门禁缺口估算，**解析推算**）：
  - 降 `max_model_len`（保持 `max_num_seqs=128`）：
    Δlen ≈ 455 个位置，`4096 → ≈3640`（取整向下留裕量，**待真机**）。
  - 降 `max_num_seqs`（保持 `max_model_len=4096`）：
    Δseqs ≈ 14 条，`128 → ≈113`（取整向下，**待真机**）。
- 换算复算：`recompute.py` 的 `path1_demand_reduction` 段，
  改 `--max-model-len` / `--max-num-seqs` / `--kv` 即可重算。

### 路 2 —— 提供给（释放可回收的启动前占用）

适用：真机确认 4.31 GiB 中有可回收部分（残留上下文、其他任务进程、可清理的
环境预留）。**上机前只列确认/释放清单，现在不碰别人的进程：**

1. 在卡节点跑 `hy-smi --showmeminfo vram` 与按进程显存列表，区分
   驱动/ECC/框架常驻（不可回收）与残留任务上下文（可回收）。
2. 复查是否有上一轮 vLLM/RCCL worker 未退干净的残留进程；有则按本仓
   `proc_registry` 归属确认后再清理。
3. 复核 ECC 模式与 DTK 运行时预留是否可配置；不可配置则计入固定预留，
   转路 3 按实测 free 冻结基线。
4. 释放后重采 3 次 free（沿用 `gpu_gate` 稳定判据 ≤0.25 GiB），
   确认 free ≥ 60.781 再放行；**不得为了过门禁压低利用率**。

### 路 3 —— 显式接受：按实测 free 冻结基线，并给门禁加断言

适用：确认 4.31 GiB 是不可回收的设备固定预留。此时必须**显式**在基线里记录
真实可用显存，而不是沿用 63.98 的标称假设：

1. 基线登记实测 total 63.98、free 59.67、已占 4.31 GiB 及归属（待真机补全）。
2. 据此反推可通过 free 检查的最高利用率：`util ≤ free/total = 0.93264`；
   基线取值须在其下并留裕量（如保留 0.01–0.02 余量，具体值待真机 profile 后定）。
3. **门禁断言（加入 G0–G9 门禁规则）**：门槛必须按实测 free 复核——
   `util × total ≤ free` 才判 PASS；只按标称 total 计算、不核对实测 free 的，
   一律视为 FAIL。断言脚本可基于 `recompute.py` 的 `fit_verdict` 段。
4. 该利用率下调是**有记录的基线决策**（附实测 free 证据与归属），与 §6 的
   静默降级性质不同。

## 6. 禁止项

- **D1 静默降利用率**：不允许"反正差 1.12 GiB，把 `gpu_memory_utilization`
  从 0.95 悄悄改成 0.93 让它跑起来"。任何 util 调整必须进基线、附实测依据，
  运行中不得自动降档；OOM/越线报缺陷，不降门槛。
- **D2 口径偷换**：不允许用 free 口径的余数（11.462 GiB）去论证 0.95 门槛
  通过；也不允许把 63.98 标称总量当成可分配量。
- **D3 压需求凑数**：不得未经真机复核就下调 `max_model_len` /
  `max_num_seqs` / 关专家或状态来掩盖占用缺陷（与 `memory_audit.md §0` 一致）。
- **D4 动他人进程**：本专项不 kill、不清理任何非本任务进程；残留归属以
  `proc_registry` 证据为准。
- **D5 无证据占用归因**：4.31 GiB 在真机取证前，不得写成"某进程占用"或
  "ECC 占用"的定论；当前只能标"非任务占用，归属待真机"。

## 7. 给 C04 基线冻结的修正参数表

> 可直接并入 C04 基线冻结文档；"口径来源"列标注每个数字的证据/源码出处。
> 标注：**证据复核** = G1/G8 证据 JSON；**源码口径** = vLLM 0.32.0 站点包；
> **仿真推算** = `budget.py` / `recompute.py`；**待真机** = 上机后实测。

| 参数 | 基线值（修正后） | 口径来源 | 状态 |
|---|---:|---|---|
| 单卡 total 显存 | 63.98 GiB（未舍入 MiB 待真机） | G1 `hardware.json`；`hw_probe.py:117` | 证据复核 |
| 单卡 free 显存（启动前实测） | 59.67 GiB | G8 `model.json` admission；`gpu_gate.py:219` | 证据复核（单次探测，上机复测） |
| 启动前已占 | 4.310 GiB | total − free；procs 为空 | 证据复核；归属待真机 |
| `gpu_memory_utilization` | 0.95（名义目标）；通过 free 检查的上限 0.93264 | `utils.py:724-725`；`free/total` 推算 | 源码口径 + 解析推算 |
| requested 预算（0.95×total） | 60.781 GiB（G8 JSON 60.785） | `utils.py:724-725`；`serve_config.py:46-49` | 源码口径 |
| 门禁缺口（requested − free） | **1.111 GiB/卡**（展示 1.12） | G8 `shortages`；`recompute.py` | 证据复核 + 解析推算 |
| 预算合计 | 48.208 GiB/卡 | `profile_run_budget.md` 分量表 | 仿真推算，待真机 |
| └ weights | 33.074 | 同上 | 仿真推算，分片口径待真机 |
| └ KV cache | 10.000 | 20,480 B/token × 4096 × 128 | 仿真推算 |
| └ GDN 状态 | 3.838 | 同上 | 仿真推算，dtype/形状待真机 |
| └ 激活峰值 | 0.388 | 同上 | 仿真推算，kernel scratch 待真机 |
| └ graph 池 | 0.000 | `enforce_eager=True` | CPU 已验证 |
| └ Engram/PLE | 0.900 | serve_config 注释实测值 | 待真机 |
| └ runner 缓冲 | 0.008 | 同上 | 仿真推算 |
| 预算 vs requested 余量 | 12.573 GiB | requested − 预算 | 仿真推算 |
| 预算 vs free 余量 | 11.462 GiB | free − 预算 | 解析推算 |
| KV 余地（free 口径） | 21.462 GiB | free − 非 KV 38.208 | 解析推算 |
| 门禁断言 | `util×total ≤ free` 否则 FAIL | 本报告 §5 路 3 | 待写入 G0–G9 门禁 |

## 8. 待真机清单（上机前阻塞，不属本专项执行范围）

1. 复测 total/free/used 三次采样，记录未舍入 MiB；按进程列出显存占用，
   归属 4.31 GiB（驱动/ECC/框架常驻 vs 可回收残留）。
2. 复核权重分片（专家/词表/共享专家复制还是分片），确认 33.074 GiB/卡成立。
3. 复核 GDN 状态 dtype/形状、MoE/QSA kernel scratch、logits 投影范围、
   Engram/PLE 驻显存实测大小。
4. 若走路 3：按实测 free 重定 util，并把 `util×total ≤ free` 断言落入门禁脚本。
5. 复算入口：`python3 acceptance/vram/recompute.py --out acceptance/vram/vram_gap_result.json`
   （CPU 可跑；参数可覆盖 total/free/util/预算分量/上下文/并发）。
